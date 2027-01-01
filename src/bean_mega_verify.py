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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from bean_lean_runner import resolve_lean_dir, run_lean
from bean_mega_ir import (
    MegaBuffer,
    MegaEdge,
    MegaExternNode,
    MegaGraph,
    MegaLayerLoop,
    MegaNode,
    MegaParamTableLoop,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_ALLOWED_AXIOMS: Set[str] = {"propext", "Classical.choice", "Quot.sound"}


def _resolve_mega_lean_dir(lean_dir: Optional[Union[str, Path]] = None) -> Path:
    return resolve_lean_dir(lean_dir, anchor=__file__)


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
    # P0-6: Complete multi-function PTXAS resource accounting (entry + ALL reachable device functions)
    stack_frame_bytes: int = 0
    total_device_spill_bytes: int = 0
    all_device_funcs_inspected: bool = False
    exact_entry_matched: bool = False
    function_reports: Tuple[Dict[str, Any], ...] = ()

    @property
    def total_spill_bytes(self) -> int:
        return self.spill_stores_bytes + self.spill_loads_bytes + self.stack_frame_bytes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compiled": self.compiled,
            "arch": self.arch,
            "kernel_name": self.kernel_name,
            "registers": self.registers,
            "spill_stores_bytes": self.spill_stores_bytes,
            "spill_loads_bytes": self.spill_loads_bytes,
            "stack_frame_bytes": self.stack_frame_bytes,
            "total_spill_bytes": self.total_spill_bytes,
            "total_device_spill_bytes": self.total_device_spill_bytes,
            "smem_static_bytes": self.smem_static_bytes,
            "cmem_bytes": self.cmem_bytes,
            "all_device_funcs_inspected": self.all_device_funcs_inspected,
            "exact_entry_matched": self.exact_entry_matched,
            "function_reports": list(self.function_reports),
            "error": self.error,
        }


def parse_ptxas_verbose_log(log: str, kernel_name: str, *, arch: str = "sm_86") -> PtxasResourceReport:
    """Strictly parse `ptxas --verbose` output across ALL entry & reachable device functions (P0-6).

    - Requires an EXACT entry-function name match for `kernel_name` (never falls back to last block!).
    - Parses BOTH `Compiling entry function` AND `Function properties for ...` / `Compiling device function`
      blocks so spills or stack frames inside non-inlined `__device__` helper functions are ALWAYS counted!
    - Fails closed (`compiled=False` / `all_device_funcs_inspected=False`) on incomplete resource lines
      or missing entry match.
    """
    fn_reports: List[Dict[str, Any]] = []
    # Primary compilation blocks: every `ptxas info : Compiling (entry|device) function '<name>'`
    comp_re = re.compile(r"ptxas info\s*:\s*Compiling\s+(entry|device)\s+function\s+'([^']+)'")
    prop_re = re.compile(
        r"ptxas info\s*:\s*Function properties for\s+([^\s\n]+)\s*\n\s*"
        r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
    )
    matches = list(comp_re.finditer(log))
    exact_entry_report: Optional[Dict[str, Any]] = None
    incomplete_reasons: List[str] = []

    for idx, m in enumerate(matches):
        seg_start = m.end()
        seg_end = matches[idx + 1].start() if (idx + 1) < len(matches) else len(log)
        seg = log[seg_start:seg_end]
        kind = m.group(1)
        raw_name = m.group(2)

        m_reg = re.search(r"Used\s+(\d+)\s+registers", seg)
        m_sm = re.search(r"(\d+)\s+bytes\s+smem", seg)
        m_cm = re.search(r"(\d+)\s+bytes\s+cmem\[0\]", seg)

        # Parse ALL `Function properties for <fn>` inside this compilation unit (the entry itself + ALL reachable device helpers!)
        prop_matches = list(prop_re.finditer(seg))
        entry_stk = 0
        entry_sp_st = 0
        entry_sp_ld = 0
        helper_reports_in_seg: List[Dict[str, Any]] = []
        if prop_matches:
            for pm in prop_matches:
                p_nm = pm.group(1)
                p_stk, p_st, p_ld = int(pm.group(2)), int(pm.group(3)), int(pm.group(4))
                if p_nm == raw_name or raw_name in p_nm:
                    entry_stk = max(entry_stk, p_stk)
                    entry_sp_st = max(entry_sp_st, p_st)
                    entry_sp_ld = max(entry_sp_ld, p_ld)
                else:
                    helper_reports_in_seg.append({
                        "kind": "device_prop",
                        "name": p_nm,
                        "parent_entry": raw_name,
                        "registers": 0,
                        "stack_frame_bytes": p_stk,
                        "spill_stores_bytes": p_st,
                        "spill_loads_bytes": p_ld,
                        "smem_static_bytes": 0,
                        "cmem_bytes": 0,
                        "total_spill_bytes": p_stk + p_st + p_ld,
                    })
        else:
            # Fallback regex if stack/spill appears without `Function properties for` header
            m_stk = re.search(r"(\d+)\s+bytes\s+stack\s+frame", seg)
            m_sp = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", seg)
            if m_stk:
                entry_stk = int(m_stk.group(1))
            if m_sp:
                entry_sp_st = int(m_sp.group(1))
                entry_sp_ld = int(m_sp.group(2))

        if m_reg is None:
            incomplete_reasons.append(f"Missing register count in ptxas output for {kind} function {raw_name!r}")

        # Check for malformed `Function properties for` without valid stack/spill metrics
        all_prop_hdrs = list(re.finditer(r"ptxas info\s*:\s*Function properties for\s+([^\s\n]+)", seg))
        if len(all_prop_hdrs) > len(prop_matches):
            incomplete_reasons.append(f"Incomplete Function properties metrics in ptxas output for {raw_name!r}")

        rec = {
            "kind": kind,
            "name": raw_name,
            "registers": int(m_reg.group(1)) if m_reg else 0,
            "stack_frame_bytes": entry_stk,
            "spill_stores_bytes": entry_sp_st,
            "spill_loads_bytes": entry_sp_ld,
            "smem_static_bytes": int(m_sm.group(1)) if m_sm else 0,
            "cmem_bytes": int(m_cm.group(1)) if m_cm else 0,
            "total_spill_bytes": entry_stk + entry_sp_st + entry_sp_ld,
        }
        fn_reports.append(rec)
        fn_reports.extend(helper_reports_in_seg)

        if kind == "entry" and raw_name == kernel_name:
            exact_entry_report = rec

    exact_matched = exact_entry_report is not None
    if not exact_matched:
        incomplete_reasons.append(f"PTXAS output did not contain exact entry function '{kernel_name}'")

    entry_regs = exact_entry_report["registers"] if exact_entry_report else 0
    entry_stk = exact_entry_report["stack_frame_bytes"] if exact_entry_report else 0
    entry_sp_st = exact_entry_report["spill_stores_bytes"] if exact_entry_report else 0
    entry_sp_ld = exact_entry_report["spill_loads_bytes"] if exact_entry_report else 0
    entry_smem = exact_entry_report["smem_static_bytes"] if exact_entry_report else 0
    entry_cmem = exact_entry_report["cmem_bytes"] if exact_entry_report else 0

    # Aggregate spills across target entry + ALL device helpers compiled for it (or standalone device funcs)
    total_dev_spills = (entry_stk + entry_sp_st + entry_sp_ld)
    max_dev_regs = entry_regs
    for fr in fn_reports:
        if fr["kind"] == "device":
            total_dev_spills += int(fr["total_spill_bytes"])
            max_dev_regs = max(max_dev_regs, int(fr["registers"]))
        elif fr["kind"] == "device_prop" and fr.get("parent_entry") in (kernel_name, None):
            total_dev_spills += int(fr["total_spill_bytes"])

    all_ok = exact_matched and len(incomplete_reasons) == 0 and len(fn_reports) > 0
    return PtxasResourceReport(
        compiled=all_ok,
        arch=arch,
        kernel_name=kernel_name,
        registers=max_dev_regs,
        spill_stores_bytes=entry_sp_st,
        spill_loads_bytes=entry_sp_ld,
        smem_static_bytes=entry_smem,
        cmem_bytes=entry_cmem,
        raw_ptxas_log=log,
        error="; ".join(incomplete_reasons),
        stack_frame_bytes=entry_stk,
        total_device_spill_bytes=total_dev_spills,
        all_device_funcs_inspected=all_ok,
        exact_entry_matched=exact_matched,
        function_reports=tuple(fn_reports),
    )


def inspect_cuda_ptxas_resources(
    cu_src: str,
    kernel_name: str,
    *,
    arch: str = "sm_86",
    maxrregcount: Optional[int] = None,
    timeout_s: float = 60.0,
) -> PtxasResourceReport:
    """Compile `cu_src` with `nvcc --ptxas-options=-v -cubin` and parse exact PTXAS metrics across ALL functions."""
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

        return parse_ptxas_verbose_log(log, kernel_name, arch=arch)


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
    lean_dir: Optional[Union[str, Path]] = None,
) -> MegaVerifyResult:
    """Independently check a compositional megakernel certificate with Lean 4."""
    t0 = time.perf_counter()
    cert_sha = _sha256_str(lean_cert_src)
    errors: List[str] = []
    try:
        pr = run_lean(["--stdin"], _resolve_mega_lean_dir(lean_dir), input_text=lean_cert_src, timeout_s=timeout_s)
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


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matches_outer = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matches_outer = False
                    break
        if matches_outer:
            s = s[1:-1].strip()
        else:
            break
    return s


def _invert_smem_strided_2d(
    body: str,
    strided_triples: Sequence[Tuple[str, str, str]],
) -> Tuple[str, int]:
    """Mechanically invert compact 2D strided SMEM packing expressions back to original GMEM offsets.

    Inverts the exact expression emitted by `bean_emit._emit_u64_expr`:
      `(((u64)(((<E1> - (<BVAR>)) / (<SVAR>))) * (u64)(<PWVAR>)) + (u64)(((<E2> - (<BVAR>)) % (<SVAR>))))`
    verifying `<E1> == <E2>` before restoring `<E1>` so Lean `strict_v1` certifies the exact
    arithmetic and indexing inside every compact 2D SMEM-handoff tile!
    """
    out = body
    total_count = 0
    for bvar, svar, pwvar in strided_triples:
        # Match the exact middle anchor: `) * (u64)(<pwvar>)) + (u64)(`
        mid_pat = f") * (u64)({pwvar})) + (u64)("
        while True:
            mid_idx = out.find(mid_pat)
            if mid_idx < 0:
                break
            # Walk backward from `mid_idx` to find matching `(` for `(u64)(<DIV_EXPR>)`
            depth = 0
            div_open = -1
            for j in range(mid_idx - 1, -1, -1):
                ch = out[j]
                if ch == ")":
                    depth += 1
                elif ch == "(":
                    if depth == 0:
                        div_open = j
                        break
                    depth -= 1
            if div_open < 7 or out[div_open - 7 : div_open] != "(((u64)":
                break
            full_open = div_open - 7
            div_inner = _strip_outer_parens(out[div_open + 1 : mid_idx])

            # Walk forward from `mid_idx + len(mid_pat)` to find matching `)` for `(u64)(<MOD_EXPR>)`
            rhs_start = mid_idx + len(mid_pat)
            depth = 0
            mod_close = -1
            for j in range(rhs_start, len(out)):
                ch = out[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        mod_close = j
                        break
                    depth -= 1
            if mod_close < 0 or mod_close + 1 >= len(out) or out[mod_close + 1] != ")":
                break
            mod_inner = _strip_outer_parens(out[rhs_start:mod_close])

            div_suffix = f" / ({svar})"
            mod_suffix = f" % ({svar})"
            if not (div_inner.endswith(div_suffix) and mod_inner.endswith(mod_suffix)):
                break
            rel1 = _strip_outer_parens(div_inner[: -len(div_suffix)])
            rel2 = _strip_outer_parens(mod_inner[: -len(mod_suffix)])
            if rel1 != rel2:
                break

            sub_suffix = f" - ({bvar})"
            sub_suffix_u64 = f" - (u64)({bvar})"
            if rel1.endswith(sub_suffix):
                orig_expr = _strip_outer_parens(rel1[: -len(sub_suffix)])
            elif rel1.endswith(sub_suffix_u64):
                orig_expr = _strip_outer_parens(rel1[: -len(sub_suffix_u64)])
            else:
                break

            full_end = mod_close + 2  # include `)` of `(u64)(...)` and outer `)` of add
            out = out[:full_open] + f"({orig_expr})" + out[full_end:]
            total_count += 1
    return out, total_count


def _invert_smem_base_subtractions(body: str, smem_base_vars: Sequence[str]) -> Tuple[str, int]:
    """Mechanically invert `((EXPR) - (u64)(__bean_smem_base_<P>))` back to `EXPR`.

    Uses balanced-parenthesis scanning (NEVER greedy regexes) so nested expressions
    and arithmetic inside `EXPR` remain untouched and verifiable by Lean `strict_v1`.
    Returns `(inverted_body, replacement_count)`.
    """
    out = body
    total_count = 0
    for bvar in smem_base_vars:
        # Pattern emitted by `bean_emit._emit_kexpr_u64` for `KBinOp("-", orig, KVar(bvar))`:
        # `(<orig_u64> - (u64)(__bean_smem_base_<P>))`
        needle = f" - (u64)({bvar}))"
        while True:
            idx = out.find(needle)
            if idx < 0:
                break
            # Walk backward from `idx` to find the matching opening `(` for this `(...)` binary subtraction
            depth = 0
            open_idx = -1
            for j in range(idx - 1, -1, -1):
                ch = out[j]
                if ch == ")":
                    depth += 1
                elif ch == "(":
                    if depth == 0:
                        open_idx = j
                        break
                    depth -= 1
            if open_idx < 0:
                break
            lhs_expr = out[open_idx + 1 : idx]
            out = out[:open_idx] + lhs_expr + out[idx + len(needle) :]
            total_count += 1
    return out, total_count


def reconstruct_standalone_from_extracted_tile(
    cu_src: str,
    op_name: str,
    km: Any,
    *,
    fn_name_override: Optional[str] = None,
    expected_smem_params: Sequence[str] = (),
) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Extract the ACTUAL `<op_name>_tile(...)` (or P1-9 SMEM-handoff variant) definition
    directly from `cu_src` and invert ONLY the mechanical device-tile wrapper into a
    standalone `__global__` CUDA kernel so `verify_ml_strict` verifies the EXACT
    arithmetic/loops/stores inside `cu_src`!

    Returns `(reconstructed_global_cuda, extracted_body_sha256, issues)`.
    """
    issues: List[str] = []
    clean_src = _strip_cpp_comments(cu_src)
    if fn_name_override:
        fn_name = fn_name_override if fn_name_override.endswith("_tile") else f"{fn_name_override}_tile"
    else:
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
    orig_params_raw = raw_params[:-4]

    # P1-9 / P1-12: Strip synthesized `u64 __bean_smem_{base,stride,pw}_<P>` params if SMEM-handoff variant
    smem_base_vars: List[str] = []
    smem_stride_vars: Dict[str, str] = {}
    smem_pw_vars: Dict[str, str] = {}
    orig_params: List[str] = []
    for p_decl in orig_params_raw:
        p_norm = _norm_ws(p_decl)
        m_sb = re.match(r"^(?:u64|uint64_t|unsigned\s+long\s+long)\s+(__bean_smem_base_([A-Za-z_]\w*))$", p_norm)
        m_ss = re.match(r"^(?:u64|uint64_t|unsigned\s+long\s+long)\s+(__bean_smem_stride_([A-Za-z_]\w*))$", p_norm)
        m_sp = re.match(r"^(?:u64|uint64_t|unsigned\s+long\s+long)\s+(__bean_smem_pw_([A-Za-z_]\w*))$", p_norm)
        if m_sb is not None:
            smem_base_vars.append(m_sb.group(1))
        elif m_ss is not None:
            smem_stride_vars[m_ss.group(2)] = m_ss.group(1)
        elif m_sp is not None:
            smem_pw_vars[m_sp.group(2)] = m_sp.group(1)
        else:
            orig_params.append(p_decl)
    if expected_smem_params:
        exp_vars = sorted(f"__bean_smem_base_{p}" for p in expected_smem_params)
        if sorted(smem_base_vars) != exp_vars:
            issues.append(
                f"SMEM-handoff tile {fn_name} base params {sorted(smem_base_vars)} != expected {exp_vars}"
            )

    # Work on inner body lines (strip outer `{` and `}`)
    inner = body_braced[1:-1]

    # P1-9 / P1-12: Invert mechanical compact 2D strided packing & flat `- (u64)(__bean_smem_base_<P>)`
    if smem_base_vars:
        strided_triples: List[Tuple[str, str, str]] = []
        flat_bases: List[str] = []
        for bvar in smem_base_vars:
            pname = bvar[len("__bean_smem_base_") :]
            if pname in smem_stride_vars and pname in smem_pw_vars:
                strided_triples.append((bvar, smem_stride_vars[pname], smem_pw_vars[pname]))
            else:
                flat_bases.append(bvar)
        n_inv = 0
        if strided_triples:
            inner, n2 = _invert_smem_strided_2d(inner, strided_triples)
            n_inv += n2
        if flat_bases:
            inner, n1 = _invert_smem_base_subtractions(inner, flat_bases)
            n_inv += n1
        if n_inv <= 0:
            issues.append(f"SMEM-handoff tile {fn_name} contains no SMEM offset shift/packing expressions")
        for v_chk in list(smem_base_vars) + list(smem_stride_vars.values()) + list(smem_pw_vars.values()):
            if re.search(rf"\b{re.escape(v_chk)}\b", inner):
                issues.append(f"SMEM-handoff tile {fn_name} retains unexpected reference to {v_chk} after inversion")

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

    # 2. Restore caller-supplied SMEM pointer slices back to original `__shared__` / dynamic `__bean_dyn_smem`
    smem_decls: Dict[str, Tuple[str, int, bool, str]] = {}
    def _collect_smem_decls(stmts: Sequence[Any]) -> None:
        from bean_kir import KDeclSmem, KIf, KLoop
        for st in stmts:
            if isinstance(st, KDeclSmem):
                ct = "float" if st.dtype == "f32" else ("int" if st.dtype == "i32" else "unsigned short")
                smem_decls[st.name] = (ct, int(st.elems_per_stage) * max(1, int(st.stages)), bool(st.dynamic), str(st.dtype))
            elif isinstance(st, KLoop):
                _collect_smem_decls(st.body)
            elif isinstance(st, KIf):
                _collect_smem_decls(st.then_body)
                _collect_smem_decls(st.else_body)
    _collect_smem_decls(km.body)
    dyn_decls = [v for v in smem_decls.values() if v[2]]
    uses_dyn_smem = bool(dyn_decls)
    uses_typed_dyn_smem = any(dt != "f32" for (_, _, _, dt) in dyn_decls)

    def _repl_smem(match: re.Match) -> str:
        ctype, nm, off_s = match.group(1).strip(), match.group(2).strip(), match.group(3).strip()
        if nm in smem_decls:
            _, total_elems, is_dyn, _dt = smem_decls[nm]
            if is_dyn:
                if uses_typed_dyn_smem:
                    return f"{ctype}* {nm} = reinterpret_cast<{ctype}*>(__bean_dyn_smem_raw + {off_s});"
                return f"float* {nm} = __bean_dyn_smem + {int(off_s) // 4};"
            return f"__shared__ {ctype} {nm}[{total_elems}];"
        return match.group(0)

    inner = re.sub(
        r"(\b(?:float|int|unsigned\s+short|unsigned\s+char)\b)\s*\*\s*(\w+)\s*=\s*reinterpret_cast<[^;]+>\(\s*smem_base\s*\+\s*(\d+)\s*\)\s*;",
        _repl_smem,
        inner,
    )

    # 2.5 Normalize mechanical tile-barrier fence `__syncthreads(); asm volatile("" ::: "memory");` -> `__syncthreads();`
    inner = inner.replace('__syncthreads(); asm volatile("" ::: "memory");', "__syncthreads();")

    # 3. Unwrap top-level CTA early-return guard `if ((!((COND)))) { ... }` -> `if ((COND)) return; ...`
    #    ONLY matching the exact mechanical `emit_cuda_device_tile` wrapper pattern.
    lines_in = inner.splitlines()
    # Strip the exact mechanical tile-exit SMEM-reuse barrier (and cp.async drain guard) emitted by `emit_cuda_device_tile`
    while lines_in and not lines_in[-1].strip():
        lines_in.pop()
    if smem_decls and lines_in and lines_in[-1].strip() == "__syncthreads();":
        lines_in.pop()
    # Also handle KBlockReduce implicit SMEM where tile exit added trailing `__syncthreads();` outside guard
    if not smem_decls and lines_in and lines_in[-1].strip() == "__syncthreads();" and "smem_base" in body_braced:
        lines_in.pop()
    while lines_in and not lines_in[-1].strip():
        lines_in.pop()
    if (
        uses_async
        and len(lines_in) >= 3
        and lines_in[-1].strip() == "#endif"
        and lines_in[-2].strip() == "bean_cp_async_wait<0>();"
        and lines_in[-3].strip().startswith("#if defined(__CUDA_ARCH__)")
    ):
        lines_in = lines_in[:-3]

    # Re-join and unwrap ALL nested top-level `if ((!((...)))) { ... }` early-return wrappers
    # (e.g. batched 3D/4D GEMMs & Split-K partials emit one guard per KEarlyReturn!)
    joined = "\n".join(lines_in)
    search_from = 0
    for _unwrap_iter in range(8):
        m_guard = re.search(r"if\s*\(\s*\(\s*!\s*\(", joined[search_from:])
        if m_guard is None:
            break
        abs_start = search_from + m_guard.start()
        if_open = joined.find("(", abs_start)
        cond_res = _extract_balanced_parens(joined, if_open)
        if cond_res is None:
            break
        cond_outer, cond_close = cond_res
        rest_after = joined[cond_close + 1 :].lstrip()
        if not rest_after.startswith("{"):
            break
        brace_start = joined.find("{", cond_close + 1)
        guard_blk = _extract_brace_body(joined, brace_start)
        if guard_blk is None:
            break
        trailing = joined[brace_start + len(guard_blk) :].strip()
        # Only unwrap if this `if` wraps the remainder of the tile function!
        if trailing:
            break
        co_s = cond_outer.strip()
        if co_s.startswith("(") and co_s.endswith(")"):
            co_s = co_s[1:-1].strip()
        if not co_s.startswith("!"):
            break
        orig_cond = co_s[1:].strip()
        prefix = joined[:abs_start]
        unwrapped = guard_blk[1:-1]
        ret_stmt = f"if ({orig_cond}) return;\n"
        joined = prefix + ret_stmt + unwrapped
        search_from = len(prefix) + len(ret_stmt)

    block_threads = int(km.launch.threads_per_cta or 128)
    if uses_dyn_smem:
        dyn_hdr = (
            "  extern __shared__ __align__(16) unsigned char __bean_dyn_smem_raw[];\n"
            if uses_typed_dyn_smem
            else "  extern __shared__ float __bean_dyn_smem[];\n"
        )
    else:
        dyn_hdr = ""
    from bean_emit import _emit_assume_guard_c_lines, cuda_device_helpers_header
    assume_hdr = ""
    if getattr(km, "assumptions", ()):
        assume_lines = _emit_assume_guard_c_lines(km.assumptions, "return", indent="  ")
        if assume_lines:
            assume_hdr = "\n".join(assume_lines) + "\n"
    reconstructed = (
        cuda_device_helpers_header()
        + "\n"
        + f'extern "C" __global__ void __launch_bounds__({block_threads})\n'
        + f"{op_name}(\n    "
        + ",\n    ".join(orig_params)
        + ")\n{\n"
        + assume_hdr
        + dyn_hdr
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
    # P1-9 & P1-10 parsed artefacts
    parsed_smem_variants: Dict[str, Tuple[str, Tuple[str, ...]]] = field(default_factory=dict)  # variant_base -> (orig_op, param_names)
    parsed_smem_bytes: int = 0
    parsed_ready_queue_spec: Optional[Dict[str, Any]] = None
    # P0-1/P0-2/P0-3 parsed artefacts
    parsed_non_const_abi: Dict[str, bool] = field(default_factory=dict)
    param_table_loops_parsed: List[Dict[str, Any]] = field(default_factory=list)
    parsed_no_restrict_abi: Dict[str, bool] = field(default_factory=dict)
    launch_geom_valid: bool = True
    no_early_exit: bool = True
    pt_runtime_disjoint_checked: bool = True
    pt_overflow_guarded: bool = True
    # Surgical Additions 3 & 4 parsed artefacts
    has_smem_optin_attr: bool = False
    smem_optin_covers_static: bool = False
    parsed_claim_chunk_size: int = 1


def _check_acquire_release_u32_helpers(clean_src: str) -> bool:
    """Verify GPU-scope `bean_mega_ld_acquire_u32` and `bean_mega_st_release_u32` across ALL branches."""
    ld_m = re.search(r"unsigned\s+int\s+bean_mega_ld_acquire_u32\s*\([^)]*\)", clean_src)
    ld_b = _extract_brace_body(clean_src, ld_m.end()) if ld_m else None
    st_m = re.search(r"void\s+bean_mega_st_release_u32\s*\([^)]*\)", clean_src)
    st_b = _extract_brace_body(clean_src, st_m.end()) if st_m else None
    if ld_b is None or st_b is None:
        return False

    def _chk_ld(seg: str) -> bool:
        return ("ld.acquire.gpu" in seg) or ("atomicAdd(" in seg and "__threadfence();" in seg)

    def _chk_st(seg: str) -> bool:
        return ("st.release.gpu" in seg) or ("__threadfence();" in seg and "atomicExch(" in seg)

    def _chk_dual(body: str, fn) -> bool:
        m = re.search(r"#if[^\n]*\n(.*?)#else\s*\n(.*?)#endif", body, flags=re.DOTALL)
        if m is not None:
            return fn(m.group(1)) and fn(m.group(2))
        return fn(body)

    return _chk_dual(ld_b, _chk_ld) and _chk_dual(st_b, _chk_st)


def _check_work_steal_helpers(clean_src: str) -> bool:
    """Verify distinct `bean_mega_ws_pop_local` (front CAS pop) & `bean_mega_ws_steal_victim` (back CAS steal),
    supporting both chunked tile-batch claims (Addition 4) and legacy single-tile form."""
    pop_m = re.search(r"int\s+bean_mega_ws_pop_local\s*\([^)]*\)", clean_src)
    pop_b = _extract_brace_body(clean_src, pop_m.end()) if pop_m else None
    st_m = re.search(r"int\s+bean_mega_ws_steal_victim\s*\([^)]*\)", clean_src)
    st_b = _extract_brace_body(clean_src, st_m.end()) if st_m else None
    if pop_b is None or st_b is None:
        return False
    pop_n = _norm_ws(pop_b)
    st_n = _norm_ws(st_b)
    # Addition 4: Chunked tile-batch form
    pop_chunk_ok = (
        ("atomicCAS(" in pop_b)
        and ("int __rem = len - (int)(__h + __t);" in pop_n)
        and ("int __take = (__rem < chunk) ? __rem : chunk;" in pop_n)
        and ("__h + (unsigned int)__take" in pop_n)
        and ("int __s = lo + (int)__h;" in pop_n)
        and ("out_end = __s + __take;" in pop_n)
        and ("return __s;" in pop_n)
    )
    st_chunk_ok = (
        ("atomicCAS(" in st_b)
        and ("int __rem = len - (int)(__h + __t);" in st_n)
        and ("int __take = (__rem < chunk) ? __rem : chunk;" in st_n)
        and ("(__t + (unsigned int)__take) << 16" in st_n)
        and ("int __e = hi - (int)__t;" in st_n)
        and ("out_end = __e;" in st_n)
        and ("return __e - __take;" in st_n)
    )
    if pop_chunk_ok and st_chunk_ok:
        return True
    # Legacy single-tile form
    pop_ok = ("atomicCAS(" in pop_b) and ("lo + (int)__h" in pop_n) and ("__h + 1u" in pop_n)
    st_ok = ("atomicCAS(" in st_b) and ("hi - 1 - (int)__t" in st_n) and ("__t + 1u" in st_n)
    return pop_ok and st_ok


def _check_smem_optin_in_launcher(launcher_body: str, kernel_name: str) -> Tuple[bool, bool]:
    """Check whether host launcher calls `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`
    with error propagation, AND whether its guard accounts for static+dynamic SMEM (Addition 3).

    Returns `(has_smem_optin_attr, smem_optin_covers_static)`.
    """
    if not launcher_body.strip():
        return False, False
    pat = re.compile(
        rf"cudaFuncSetAttribute\s*\(\s*{re.escape(kernel_name)}\s*,\s*"
        rf"cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*smem_bytes\s*\)"
    )
    m = pat.search(launcher_body)
    if m is None:
        return False, False
    # Verify non-cudaSuccess error propagation after cudaFuncSetAttribute
    after = _norm_ws(launcher_body[m.end() : m.end() + 180])
    err_checked = ("if (err != cudaSuccess) return" in after)
    if not err_checked:
        return False, False
    # Check whether the enclosing guard (if any) accounts for static+dynamic SMEM
    prefix = launcher_body[: m.start()]
    # Find enclosing `if (...) {` immediately preceding the call
    open_braces: List[int] = []
    for i, ch in enumerate(prefix):
        if ch == "{":
            open_braces.append(i)
        elif ch == "}":
            if open_braces:
                open_braces.pop()
    if not open_braces:
        # Unconditional cudaFuncSetAttribute call -> always covers static+dynamic!
        return True, True
    last_b = open_braces[-1]
    seg_start = max(prefix.rfind(";", 0, last_b), prefix.rfind("{", 0, last_b), prefix.rfind("}", 0, last_b))
    hdr = _norm_ws(prefix[seg_start + 1 : last_b])
    covers_static = (
        ("eff_static_smem" in hdr)
        or ("static_smem_bytes" in hdr)
        or ("sharedSizeBytes" in hdr)
        or (not hdr.startswith("if"))
    )
    return True, covers_static


def _parse_int_array_init(src: str, var_name: str) -> Optional[List[int]]:
    m = re.search(rf"const\s+int\s+{re.escape(var_name)}\s*\[\s*\d+\s*\]\s*=\s*\{{([^}}]*)\}}\s*;", src)
    if m is not None:
        vals: List[int] = []
        for tok in m.group(1).split(","):
            t = tok.strip()
            if not t or not t.lstrip("-").isdigit():
                return None
            vals.append(int(t))
        return vals
    # P0-6: Support `__shared__ int var[G];` + `var[i] = <int>;` initialization
    ms = re.search(rf"__shared__\s+int\s+{re.escape(var_name)}\s*\[\s*(\d+)\s*\]\s*;", src)
    if ms is None:
        return None
    n_sz = int(ms.group(1))
    slots: Dict[int, int] = {}
    for ma in re.finditer(rf"\b{re.escape(var_name)}\s*\[\s*(\d+)\s*\]\s*=\s*(-?\d+)\s*;", src):
        idx = int(ma.group(1))
        if idx in slots:
            return None  # duplicate/conflicting init
        slots[idx] = int(ma.group(2))
    if len(slots) != n_sz or any(i not in slots for i in range(n_sz)):
        return None
    return [slots[i] for i in range(n_sz)]


def _parse_expr_array_init(src: str, var_name: str) -> Optional[List[str]]:
    m = re.search(rf"const\s+int\s+{re.escape(var_name)}\s*\[\s*\d+\s*\]\s*=\s*\{{([^}}]*)\}}\s*;", src)
    if m is not None:
        return [_norm_ws(a) for a in _split_top_level_args(m.group(1))]
    # P0-6: Support `__shared__ int var[G];` + `var[i] = <expr>;` initialization
    ms = re.search(rf"__shared__\s+int\s+{re.escape(var_name)}\s*\[\s*(\d+)\s*\]\s*;", src)
    if ms is None:
        return None
    n_sz = int(ms.group(1))
    slots: Dict[int, str] = {}
    for ma in re.finditer(rf"\b{re.escape(var_name)}\s*\[\s*(\d+)\s*\]\s*=\s*([^;]+);", src):
        idx = int(ma.group(1))
        if idx in slots:
            return None
        slots[idx] = _norm_ws(ma.group(2))
    if len(slots) != n_sz or any(i not in slots for i in range(n_sz)):
        return None
    return [slots[i] for i in range(n_sz)]


def _check_launch_geometry_in_launcher(
    launcher_body: str,
    kernel_name: str,
    graph_name: str,
    topo: Sequence[str],
    expected_block_threads: int,
    *,
    resolved_grids: Dict[str, Tuple[Any, Any, Any]],
    pt_node_ids: Set[str],
    expected_fb_base_args: Optional[List[str]] = None,
    loop_node_ids: Optional[Set[str]] = None,
) -> Tuple[bool, List[str]]:
    """Verify exact `<<<grid, block, smem, stream>>>` launch geometry in host launcher (P0-3).

    Rejects half-sized launch blocks (`block_threads / 2`, `dim3(64, 1, 1)` when 128 required),
    mismatched `const int block_threads`, and truncated fallback grid launches.
    """
    issues: List[str] = []
    if not launcher_body.strip():
        return False, ["Missing host launcher function body"]
    m_bt = re.search(r"const\s+int\s+block_threads\s*=\s*(\d+)\s*;", launcher_body)
    if m_bt is None or int(m_bt.group(1)) != int(expected_block_threads):
        issues.append(
            f"Host launcher block_threads ({m_bt.group(1) if m_bt else None}) != expected {expected_block_threads}"
        )
    # Check persistent kernel launch `kernel_name<<<grid, block, smem, stream>>>`
    m_kl = re.search(rf"\b{re.escape(kernel_name)}\s*<<<([^>]+)>>>", launcher_body)
    if m_kl is None:
        issues.append(f"Host launcher missing persistent launch for {kernel_name}")
    else:
        l_args = [_norm_ws(a) for a in _split_top_level_args(m_kl.group(1))]
        if len(l_args) < 3:
            issues.append(f"Malformed persistent launch config for {kernel_name}: {m_kl.group(1)!r}")
        else:
            if l_args[0] not in ("dim3(req_ctas, 1, 1)", "req_ctas"):
                issues.append(f"Unexpected persistent grid launch expression: {l_args[0]!r}")
            valid_blk = {
                "dim3(block_threads, 1, 1)",
                "block_threads",
                f"dim3({expected_block_threads}, 1, 1)",
                str(expected_block_threads),
            }
            if l_args[1] not in valid_blk:
                issues.append(
                    f"Persistent launch block geometry {l_args[1]!r} != expected block_threads={expected_block_threads}"
                )
            if l_args[2] != "smem_bytes":
                issues.append(f"Persistent launch smem expression {l_args[2]!r} != 'smem_bytes'")

    # Check every fallback kernel launch `bean_mega_fb_<graph>_<nid><<<grid, block, smem, stream>>>`
    def _c_host_grid(v: Any) -> str:
        return _norm_ws(str(v).strip().replace("cdiv(", "bean_mega_host_cdiv("))

    valid_blk = {
        "dim3(block_threads, 1, 1)",
        "block_threads",
        f"dim3({expected_block_threads}, 1, 1)",
        str(expected_block_threads),
    }
    for nid in topo:
        fb_nm = f"bean_mega_fb_{graph_name}_{nid}"
        m_fb = re.search(rf"\b{re.escape(fb_nm)}\s*<<<([^>]+)>>>", launcher_body)
        if m_fb is None:
            issues.append(f"Host launcher missing fallback launch for {fb_nm}")
            continue
        fb_args = [_norm_ws(a) for a in _split_top_level_args(m_fb.group(1))]
        if len(fb_args) < 3:
            issues.append(f"Malformed fallback launch config for {fb_nm}")
            continue
        if fb_args[1] not in valid_blk:
            issues.append(f"Fallback launch {fb_nm} block geometry {fb_args[1]!r} != block_threads={expected_block_threads}")
        if nid not in pt_node_ids:
            g = resolved_grids[nid]
            exp_g3 = _norm_ws(f"dim3({_c_host_grid(g[0])}, {_c_host_grid(g[1])}, {_c_host_grid(g[2])})")
            if fb_args[0] != exp_g3:
                issues.append(f"Fallback launch {fb_nm} grid {fb_args[0]!r} != expected {exp_g3!r}")
        if expected_fb_base_args is not None:
            fb_call_par = _extract_balanced_parens(launcher_body, m_fb.end())
            if fb_call_par is None:
                issues.append(f"Host launcher malformed fallback argument list for {fb_nm}")
            else:
                got_call_args = [_norm_ws(a) for a in _split_top_level_args(fb_call_par[0])]
                exp_call_args = list(expected_fb_base_args) + (["layer"] if (loop_node_ids and nid in loop_node_ids) else [])
                if got_call_args != exp_call_args:
                    issues.append(
                        f"Host launcher fallback call {fb_nm} arguments {got_call_args!r} != expected {exp_call_args!r}"
                    )
    return (len(issues) == 0), issues


def _has_unauthorized_early_exit(
    src: str,
    *,
    allowed_return_patterns: Sequence[str] = (),
    allowed_continue_patterns: Sequence[str] = (),
    allowed_break_patterns: Sequence[str] = (),
) -> List[str]:
    """Detect unauthorized `return`, `continue`, `break`, or `goto` inside executable CUDA blocks (P0-3)."""
    issues: List[str] = []
    if re.search(r"\bgoto\b", src):
        issues.append("Unauthorized 'goto' control-flow statement detected")

    # Line-by-line check on normalized statements (split by ';' and braces while keeping if-headers attached)
    norm = re.sub(r"\s+", " ", src)
    for kw, allowed in (
        ("return", allowed_return_patterns),
        ("continue", allowed_continue_patterns),
        ("break", allowed_break_patterns),
    ):
        for m in re.finditer(rf"\b{kw}\b", norm):
            # Capture enclosing statement prefix up to 120 chars back (starting after last ';' or '{' or '}')
            win_start = max(0, m.start() - 140)
            prefix = norm[win_start : m.end() + 20]
            # Trim to last statement boundary before `if (` or statement start
            last_sep = max(prefix.rfind(";", 0, m.start() - win_start), prefix.rfind("{", 0, m.start() - win_start), prefix.rfind("}", 0, m.start() - win_start))
            stmt = prefix[last_sep + 1 :].strip()
            if not any(re.search(pat, stmt) for pat in allowed):
                issues.append(f"Unauthorized '{kw}' control-flow statement: {stmt[:90]!r}")
    return issues


def _split_top_level_cpp_stmts(src: str) -> Optional[List[str]]:
    """Split a comment-stripped C++ block interior into top-level statements/compound blocks.

    Returns `None` on unbalanced braces/parentheses so callers fail closed.
    Preserves `if (...) { ... }` as a single top-level guarded statement (distinct from a bare
    `{ ... }` block or an unguarded `if (__bean_pt_valid == 0) return;`).
    """
    stmts: List[str] = []
    n = len(src)
    i = 0
    start = 0
    brace_depth = 0
    paren_depth = 0
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                return None
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                return None
            if brace_depth == 0 and paren_depth == 0:
                seg = src[start : i + 1].strip()
                if seg:
                    stmts.append(seg)
                start = i + 1
        elif ch == ";" and brace_depth == 0 and paren_depth == 0:
            seg = src[start : i + 1].strip()
            if seg:
                stmts.append(seg)
            start = i + 1
        i += 1
    if brace_depth != 0 or paren_depth != 0 or in_str is not None:
        return None
    tail = src[start:].strip()
    if tail:
        stmts.append(tail)
    return stmts


def _required_pt_cross_pairs_verify(
    pt_loops: Sequence[MegaParamTableLoop],
    bmap: Dict[str, Any],
) -> List[Tuple[str, int, str, int, str, str]]:
    """Independently compute required cross-table disjointness check pairs for `pt_loops`."""
    out: List[Tuple[str, int, str, int, str, str]] = []
    seen: Set[Tuple[str, int, str, int, str, str]] = set()
    for pt in pt_loops:
        np_expr = str(pt.num_params_dim)
        tbs = list(pt.table_buffers)
        for ia in range(len(tbs)):
            ta = tbs[ia]
            ba = bmap[ta]
            for ib in range(ia + 1, len(tbs)):
                tb = tbs[ib]
                bb = bmap[tb]
                if ta == tb:
                    continue
                if not (ba.is_writable or bb.is_writable):
                    continue
                pk = (ta, ba.elem_bytes, tb, bb.elem_bytes, pt.lengths_buffer, np_expr)
                if pk not in seen:
                    seen.add(pk)
                    out.append(pk)
    return out


def _check_kernel_pt_disjoint_prologue(
    body_src: str,
    pt_loops: Sequence[MegaParamTableLoop],
    bmap: Dict[str, Any],
    *,
    kernel_label: str,
) -> Tuple[bool, List[str]]:
    """Structurally verify device-side param-table disjointness prologue at top-level depth (Audit Finding 3).

    Parses top-level C++ statements of the kernel body before any tile loop/call and verifies
    an UNGUARDED, strictly ordered sequence at kernel brace depth 0:
      0. Only benign `__shared__` declarations before the prologue
      1. `__shared__ int __bean_pt_valid;`
      2. `if (threadIdx.x == 0) __bean_pt_valid = 1;`
      3. `__syncthreads();`
      4. Bare unguarded `{ ... }` compound block containing ONLY:
         - `int __pt_ok = 0;` (first)
         - Every required `if (__pt_ok == 0) __pt_ok = bean_validate_param_table_device(...);`
           and cross-table `if (__pt_ok == 0) __pt_ok = bean_validate_param_tables_cross_device(...);`
         - `if (__pt_ok != 0) atomicExch(&__bean_pt_valid, 0);` (last)
      5. `__syncthreads();`
      6. `if (__bean_pt_valid == 0) return;`
    Any enclosing `if (0) { ... }`, `if (threadIdx.x == 0) { ... }`, guard mutation, dropped
    barrier, or missing single/cross-table check fails closed!
    """
    issues: List[str] = []
    if not pt_loops:
        return True, []

    clean_body = _strip_cpp_comments(body_src)
    top_stmts = _split_top_level_cpp_stmts(clean_body)
    if top_stmts is None:
        issues.append(f"{kernel_label} has unbalanced braces/parentheses in body; failing closed")
        return False, issues

    # Locate the top-level `__shared__ int __bean_pt_valid;` declaration
    decl_idx = -1
    for idx, st in enumerate(top_stmts):
        stn = _norm_ws(st)
        if re.fullmatch(r"__shared__\s+int\s+__bean_pt_valid\s*;", stn):
            decl_idx = idx
            break
        # Reject any executable control flow, tile calls, or returns BEFORE the disjointness prologue!
        if not re.fullmatch(r"(?:extern\s+)?__shared__\s+[^;{}]+;", stn):
            issues.append(
                f"{kernel_label} has non-__shared__ statement before __bean_pt_valid prologue: {stn[:80]!r}"
            )
            return False, issues

    if decl_idx < 0 or decl_idx + 5 >= len(top_stmts):
        issues.append(f"{kernel_label} missing required top-level __bean_pt_valid prologue sequence")
        return False, issues

    st_init = _norm_ws(top_stmts[decl_idx + 1])
    st_sync1 = _norm_ws(top_stmts[decl_idx + 2])
    st_val_blk_raw = top_stmts[decl_idx + 3].strip()
    st_sync2 = _norm_ws(top_stmts[decl_idx + 4])
    st_exit = _norm_ws(top_stmts[decl_idx + 5])

    if not re.fullmatch(r"if\s*\(\s*threadIdx\.x\s*==\s*0\s*\)\s*__bean_pt_valid\s*=\s*1\s*;", st_init):
        issues.append(f"{kernel_label} missing top-level `if (threadIdx.x == 0) __bean_pt_valid = 1;`, got: {st_init[:80]!r}")
        return False, issues

    if not re.fullmatch(r"__syncthreads\s*\(\s*\)\s*;", st_sync1):
        issues.append(f"{kernel_label} missing top-level unguarded `__syncthreads();` after init, got: {st_sync1[:80]!r}")
        return False, issues

    # Must be a BARE compound block `{ ... }` (rejects `if (0) { ... }`, `if (threadIdx.x == 0) { ... }`, etc.!)
    if not (st_val_blk_raw.startswith("{") and st_val_blk_raw.endswith("}")):
        issues.append(
            f"{kernel_label} validation block must be a bare unguarded `{{ ... }}` block at top level, "
            f"got: {_norm_ws(st_val_blk_raw)[:80]!r}"
        )
        return False, issues

    if not re.fullmatch(r"__syncthreads\s*\(\s*\)\s*;", st_sync2):
        issues.append(f"{kernel_label} missing top-level unguarded `__syncthreads();` before exit check, got: {st_sync2[:80]!r}")
        return False, issues

    if not re.fullmatch(r"if\s*\(\s*__bean_pt_valid\s*==\s*0\s*\)\s*return\s*;", st_exit):
        issues.append(
            f"{kernel_label} missing top-level unguarded `if (__bean_pt_valid == 0) return;` "
            f"(guarded/nested exit rejected), got: {st_exit[:80]!r}"
        )
        return False, issues

    # Parse interior of the bare validation block `{ ... }` structurally
    val_stmts = _split_top_level_cpp_stmts(st_val_blk_raw[1:-1])
    if val_stmts is None or len(val_stmts) < 3:
        issues.append(f"{kernel_label} malformed validation block interior")
        return False, issues

    if not re.fullmatch(r"int\s+__pt_ok\s*=\s*0\s*;", _norm_ws(val_stmts[0])):
        issues.append(f"{kernel_label} validation block must start with `int __pt_ok = 0;`, got: {_norm_ws(val_stmts[0])[:80]!r}")
        return False, issues

    if not re.fullmatch(
        r"if\s*\(\s*__pt_ok\s*(?:!=\s*0|<\s*0)\s*\)\s*(?:atomicExch\s*\(\s*&__bean_pt_valid\s*,\s*0\s*\)|__bean_pt_valid\s*=\s*0)\s*;",
        _norm_ws(val_stmts[-1]),
    ):
        issues.append(
            f"{kernel_label} missing valid unguarded error propagation setting __bean_pt_valid to 0 when __pt_ok != 0 "
            f"(broken flag propagation / guard mutation rejected), got: {_norm_ws(val_stmts[-1])[:80]!r}"
        )
        return False, issues

    # Every middle statement MUST be a plain unguarded validator call (no `if (0) { ... }`, no `__pt_ok = 0;`, no overwrites!)
    middle_norm: List[str] = []
    allowed_call_re = re.compile(
        r"^if\s*\(\s*__pt_ok\s*==\s*0\s*\)\s*__pt_ok\s*=\s*bean_validate_param_tables?(?:_cross)?_device\s*\([^;{}]+\)\s*;$"
    )
    for mst in val_stmts[1:-1]:
        mn = _norm_ws(mst)
        if not allowed_call_re.fullmatch(mn):
            issues.append(f"{kernel_label} unauthorized/guarded statement inside param-table validation block: {mn[:90]!r}")
            return False, issues
        middle_norm.append(mn)
    middle_set = set(middle_norm)

    # Verify every required single-table check is present
    seen_req: Set[Tuple[str, str, str, int]] = set()
    for pt in pt_loops:
        np_expr = str(pt.num_params_dim)
        for tb in pt.table_buffers:
            eb = bmap[tb].elem_bytes
            ck = (tb, pt.lengths_buffer, np_expr, eb)
            if ck in seen_req:
                continue
            seen_req.add(ck)
            expected_stmt = _norm_ws(
                f"if (__pt_ok == 0) __pt_ok = bean_validate_param_table_device("
                f"reinterpret_cast<const void* const*>({tb}), {pt.lengths_buffer}, {np_expr}, {eb});"
            )
            if expected_stmt not in middle_set:
                issues.append(f"{kernel_label} missing validated single-table call for table buffer {tb!r}")
                return False, issues

    # Verify every required cross-table pairwise disjointness check is present
    for ta, eb_a, tb, eb_b, lbuf, np_expr in _required_pt_cross_pairs_verify(pt_loops, bmap):
        expected_cross_ab = _norm_ws(
            f"if (__pt_ok == 0) __pt_ok = bean_validate_param_tables_cross_device("
            f"reinterpret_cast<const void* const*>({ta}), {eb_a}, "
            f"reinterpret_cast<const void* const*>({tb}), {eb_b}, {lbuf}, {np_expr});"
        )
        expected_cross_ba = _norm_ws(
            f"if (__pt_ok == 0) __pt_ok = bean_validate_param_tables_cross_device("
            f"reinterpret_cast<const void* const*>({tb}), {eb_b}, "
            f"reinterpret_cast<const void* const*>({ta}), {eb_a}, {lbuf}, {np_expr});"
        )
        if expected_cross_ab not in middle_set and expected_cross_ba not in middle_set:
            issues.append(
                f"{kernel_label} missing validated cross-table disjointness call for ({ta!r}, {tb!r})"
            )
            return False, issues

    return True, []


_CANONICAL_PT_VALIDATOR_SIG = _norm_ws(
    "__device__ __noinline__ int bean_validate_param_table_device("
    " const void* const* ptrs, const int* lengths, int num_params, int elem_bytes)"
)
_CANONICAL_PT_VALIDATOR_BODY = _norm_ws("""{
  if (num_params <= 0 || elem_bytes <= 0 || ptrs == nullptr || lengths == nullptr) return -1;
  unsigned long long max_len = (~0ULL) / (unsigned long long)elem_bytes;
  for (int i = (int)threadIdx.x; i < num_params; i += (int)blockDim.x) {
    int li = lengths[i];
    if (li < 0) return -2;
    if (li == 0) continue;
    if (ptrs[i] == nullptr) return -3;
    if ((unsigned long long)li > max_len) return -4;
    unsigned long long bytes_i = (unsigned long long)li * (unsigned long long)elem_bytes;
    unsigned long long a0 = (unsigned long long)(uintptr_t)ptrs[i];
    unsigned long long a1 = a0 + bytes_i;
    if (a1 < a0) return -4;
    for (int j = i + 1; j < num_params; ++j) {
      int lj = lengths[j];
      if (lj <= 0) continue;
      if (ptrs[j] == nullptr) return -3;
      if ((unsigned long long)lj > max_len) return -4;
      unsigned long long bytes_j = (unsigned long long)lj * (unsigned long long)elem_bytes;
      unsigned long long b0 = (unsigned long long)(uintptr_t)ptrs[j];
      unsigned long long b1 = b0 + bytes_j;
      if (b1 < b0) return -4;
      if (a0 < b1 && b0 < a1) return -5;
    }
  }
  return 0;
}""")

_CANONICAL_PT_CROSS_VALIDATOR_SIG = _norm_ws(
    "__device__ __noinline__ int bean_validate_param_tables_cross_device("
    " const void* const* ptrs_a, int elem_bytes_a,"
    " const void* const* ptrs_b, int elem_bytes_b,"
    " const int* lengths, int num_params)"
)
_CANONICAL_PT_CROSS_VALIDATOR_BODY = _norm_ws("""{
  if (num_params <= 0 || elem_bytes_a <= 0 || elem_bytes_b <= 0 || ptrs_a == nullptr || ptrs_b == nullptr || lengths == nullptr) return -1;
  unsigned long long max_len_a = (~0ULL) / (unsigned long long)elem_bytes_a;
  unsigned long long max_len_b = (~0ULL) / (unsigned long long)elem_bytes_b;
  for (int i = (int)threadIdx.x; i < num_params; i += (int)blockDim.x) {
    int li = lengths[i];
    if (li < 0) return -2;
    if (li == 0) continue;
    if (ptrs_a[i] == nullptr) return -3;
    if ((unsigned long long)li > max_len_a) return -4;
    unsigned long long bytes_a = (unsigned long long)li * (unsigned long long)elem_bytes_a;
    unsigned long long a0 = (unsigned long long)(uintptr_t)ptrs_a[i];
    unsigned long long a1 = a0 + bytes_a;
    if (a1 < a0) return -4;
    for (int j = 0; j < num_params; ++j) {
      int lj = lengths[j];
      if (lj <= 0) continue;
      if (ptrs_b[j] == nullptr) return -3;
      if ((unsigned long long)lj > max_len_b) return -4;
      unsigned long long bytes_b = (unsigned long long)lj * (unsigned long long)elem_bytes_b;
      unsigned long long b0 = (unsigned long long)(uintptr_t)ptrs_b[j];
      unsigned long long b1 = b0 + bytes_b;
      if (b1 < b0) return -4;
      if (a0 < b1 && b0 < a1) return -5;
    }
  }
  return 0;
}""")


def _check_device_param_table_validator(
    clean_src: str,
    kbody: str,
    ordered_pt_loops: Sequence[MegaParamTableLoop],
    bmap: Dict[str, Any],
) -> Tuple[bool, bool, List[str]]:
    """Verify exact canonical emitted device-side runtime disjointness & overflow validators (P0-2 / Finding 3).

    NEVER trusts `pt.require_disjoint_entries` as evidence — matches BOTH
    `bean_validate_param_table_device` and (when cross-table pairs exist)
    `bean_validate_param_tables_cross_device` against their EXACT normalized canonical
    signatures & bodies (rejecting any injected early `return 0;`, altered loop bound,
    altered comparison, or macro shadowing), AND structurally verifies the persistent
    kernel prologue at top-level depth!
    Returns `(runtime_disjoint_ok, overflow_guarded_ok, issues)`.
    """
    issues: List[str] = []
    if not ordered_pt_loops:
        return True, True, []

    # Reject preprocessor macro shadowing of the device validators
    if re.search(r"#\s*define\s+bean_validate_param_tables?(?:_cross)?_device\b", clean_src):
        issues.append("Forbidden #define shadowing bean_validate_param_table*_device")
        return False, False, issues

    def _verify_exact_device_fn(fn_name: str, expected_sig: str, expected_body: str) -> bool:
        defs = list(re.finditer(rf"__device__\s+__noinline__\s+int\s+{fn_name}\s*\([^)]*\)\s*\{{", clean_src))
        if len(defs) != 1:
            issues.append(f"Expected exactly 1 definition of {fn_name}, found {len(defs)}")
            return False
        m = defs[0]
        sig_got = _norm_ws(clean_src[m.start() : m.end() - 1])
        if sig_got != expected_sig:
            issues.append(f"{fn_name} signature mismatch (tampered/non-canonical signature rejected)")
            return False
        blk = _extract_brace_body(clean_src, m.end() - 1)
        if blk is None:
            issues.append(f"{fn_name} body brace extraction failed")
            return False
        if _norm_ws(blk) != expected_body:
            issues.append(
                f"{fn_name} body does NOT match exact canonical validator "
                f"(early return, altered comparison, or altered loop bound rejected)"
            )
            return False
        return True

    single_ok = _verify_exact_device_fn(
        "bean_validate_param_table_device",
        _CANONICAL_PT_VALIDATOR_SIG,
        _CANONICAL_PT_VALIDATOR_BODY,
    )
    cross_pairs = _required_pt_cross_pairs_verify(ordered_pt_loops, bmap)
    cross_ok = True
    if cross_pairs:
        cross_ok = _verify_exact_device_fn(
            "bean_validate_param_tables_cross_device",
            _CANONICAL_PT_CROSS_VALIDATOR_SIG,
            _CANONICAL_PT_CROSS_VALIDATOR_BODY,
        )

    disj_ok = single_ok and cross_ok
    ovf_ok = single_ok and cross_ok

    # Verify persistent kernel prologue structurally at top-level depth!
    prol_ok, prol_issues = _check_kernel_pt_disjoint_prologue(
        kbody, ordered_pt_loops, bmap, kernel_label="Persistent kernel"
    )
    if not prol_ok:
        disj_ok = False
        issues.extend(prol_issues)

    return disj_ok, ovf_ok, issues


def parse_emitted_mega_cuda(
    cu_src: str,
    graph: MegaGraph,
    tile_modules: Dict[str, Any],
    resolved_grids: Dict[str, Tuple[Any, Any, Any]],
    *,
    scheduling_mode: str = "static",
    expected_block_threads: Optional[int] = None,
    effective_edges: Optional[Sequence[MegaEdge]] = None,
    expected_node_param_smem: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> ParsedMegaCudaResult:
    """Independently parse the ACTUAL emitted CUDA persistent megakernel source (P0-1..P0-4, P1-9, P1-10).

    Extracts and verifies against `graph` using structured AST & control-flow analysis:
      - `bean_mega_signal_counter`, `bean_mega_wait_counter`, `bean_mega_ld_acquire_u32`,
        `bean_mega_st_release_u32`, and (for `work_steal`) `bean_mega_ws_pop_local` + `bean_mega_ws_steal_victim`,
      - persistent `__global__ void bean_mega_<name>_kernel` launch bounds and launcher `smem_bytes`,
      - ALL sequential bounded `for (int <lv> = 0; <lv> < <num_layers_dim>; ++<lv>)` layer loops
        and exact AST-parsed cross-layer barrier waits,
      - P1-9 SMEM handoff tile calls (`<op>__smem_<params>_tile`, `__bean_mega_smem + <off>`,
        `__bean_smem_base_<P>`, unguarded `__syncthreads();` between producer & consumer),
      - P1-10 unified DAG-wide `dynamic_ready` ready queue (`__bean_ready_q`, `__bean_q_tail`,
        `__bean_grp_cursor`, `__bean_grp_done_tiles`, `__bean_grp_done_deps`, `__rg_init_indeg`,
        `__threadfence()`, `bean_mega_st_release_u32`) AND distinct `work_steal` (per-CTA local
        deque pop + victim-steal probe loop!),
      - matching per-node fallback kernels `bean_mega_fb_<graph.name>_<nid>`.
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
        _partition_graph_regions,
        _required_node_grid_exprs,
        _rewrite_km_for_smem_handoff,
        _validate_layer_loops_structure,
        _validate_param_table_loops_structure,
    )

    try:
        loop_by_node, loop_order, ordered_loops = _validate_layer_loops_structure(graph, topo)
        pt_loop_by_node, pt_loop_order, ordered_pt_loops = _validate_param_table_loops_structure(
            graph, topo, loop_by_node
        )
        regions, node_to_global_gid = _partition_graph_regions(
            topo, loop_by_node, edges_use, pt_loop_by_node=pt_loop_by_node
        )
    except Exception as exc:
        issues.append(f"Invalid MegaLayerLoop / MegaParamTableLoop / region structure: {exc}")
        return ParsedMegaCudaResult(
            ok=False, emitted_sha256=emitted_sha, kernel_found=False, block_threads=0,
            has_release_fence=False, has_acquire_wait=False,
            parsed_stages=[], layer_loop_parsed=None, layer_loops_parsed=[], issues=tuple(issues),
        )

    req_grids = _required_node_grid_exprs(graph, tile_modules)

    # Parse launcher `const int smem_bytes = <N>;`
    m_smem_b = re.search(r"const\s+int\s+smem_bytes\s*=\s*(\d+)\s*;", clean)
    parsed_smem_bytes = int(m_smem_b.group(1)) if m_smem_b else 0

    # 1. Inspect helper definitions (`bean_mega_signal_counter`, `bean_mega_wait_counter`, P1-10 helpers)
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
    has_acq_rel_u32 = _check_acquire_release_u32_helpers(clean)
    has_ws_helpers = _check_work_steal_helpers(clean) if scheduling_mode == "work_steal" else False

    # 2. Locate persistent __global__ kernel body
    kname = f"bean_mega_{graph.name}_kernel"
    km_re = re.search(
        rf"__global__\s+void\s+__launch_bounds__\(\s*(\d+)\s*(?:,\s*\d+\s*)?\)\s*{re.escape(kname)}\s*\(",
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

    # P2-12/P0-1: Parse actual kernel ABI parameter constness AND `__restrict__` presence
    parsed_non_const_abi: Dict[str, bool] = {}
    parsed_no_restrict_abi: Dict[str, bool] = {}
    for pdecl in _split_top_level_args(kpar[0]):
        pd_s = _norm_ws(pdecl)
        m_pn = re.search(r"\b([A-Za-z_]\w*)\s*$", pd_s)
        if m_pn:
            pname_abi = m_pn.group(1)
            parsed_non_const_abi[pname_abi] = not pd_s.startswith("const ")
            parsed_no_restrict_abi[pname_abi] = ("__restrict__" not in pd_s)

    # Extract host launcher body once for P2-12 / P0-3 host-validation & launch-geometry auditing
    launcher_name = f"bean_launch_mega_{graph.name}"
    l_re = re.search(rf"\bint\s+{re.escape(launcher_name)}\s*\(", clean)
    launcher_body = ""
    launcher_base_arg_names: Optional[List[str]] = None
    if l_re is not None:
        l_par = _extract_balanced_parens(clean, l_re.end() - 1)
        if l_par is not None:
            # Extract base parameter names (all buffer + dim args preceding `__mega_counters`)
            l_pnames: List[str] = []
            for p_decl in _split_top_level_args(l_par[0]):
                m_pn = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", p_decl.strip())
                if m_pn:
                    nm = m_pn.group(1)
                    if nm == "__mega_counters":
                        break
                    l_pnames.append(nm)
            if l_pnames:
                launcher_base_arg_names = l_pnames
            l_blk = _extract_brace_body(clean, l_par[1] + 1)
            if l_blk is not None:
                launcher_body = l_blk[1:-1]

    # P0-3 / Audit Finding 2: Verify exact `<<<grid, block, smem, stream>>>(args...)` launch geometry & args
    launch_geom_ok, launch_geom_issues = _check_launch_geometry_in_launcher(
        launcher_body,
        kname,
        graph.name,
        topo,
        int(expected_block_threads if expected_block_threads is not None else parsed_bt),
        resolved_grids=resolved_grids,
        pt_node_ids=set(pt_loop_by_node.keys()),
        expected_fb_base_args=launcher_base_arg_names,
        loop_node_ids=set(loop_by_node.keys()),
    )
    issues.extend(launch_geom_issues)

    # Surgical Addition 3: Audit `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` in host launcher
    has_smem_optin_attr, smem_optin_covers_static = _check_smem_optin_in_launcher(launcher_body, kname)

    # P0-2: Independently verify actual emitted device-side parameter-table disjointness & overflow checks
    pt_runtime_disj_ok, pt_overflow_ok, pt_dev_issues = _check_device_param_table_validator(
        clean, kbody, ordered_pt_loops, bmap
    )
    issues.extend(pt_dev_issues)

    # P0-FixA: Collect expected dynamic assume guards across all nodes for persistent, fallback & launcher verification!
    expected_assume_return_pats: List[str] = []
    expected_assume_checks: List[Tuple[str, str, int, str]] = []  # (gdim, op, val, nid)
    _abi_dim_set_v = set(graph.dim_args)
    for nid in topo:
        n_a = nmap[nid]
        prog_a, _km_a = tile_modules[n_a.op_name]
        for cl in getattr(prog_a, "assumptions", ()):
            bval = n_a.dim_bindings.get(cl.dim, cl.dim)
            if isinstance(bval, int):
                continue
            gdim = str(bval)
            if gdim in _abi_dim_set_v:
                expected_assume_checks.append((gdim, cl.op, int(cl.value), nid))
                if cl.op == "mod":
                    expected_assume_return_pats.append(
                        rf"^if\s*\(\s*\(\s*{re.escape(gdim)}\s*%\s*{int(cl.value)}\s*\)\s*!=\s*0\s*\)\s*return\s*;"
                    )
                    if not re.search(rf"if\s*\(\s*\(\s*{re.escape(gdim)}\s*%\s*{int(cl.value)}\s*\)\s*!=\s*0\s*\)\s*return\s*;", kbody):
                        issues.append(f"Persistent megakernel missing kernel-entry assume guard for {gdim} % {int(cl.value)} == 0 (node {nid})")
                    if not re.search(rf"if\s*\(\s*\(\s*{re.escape(gdim)}\s*%\s*{int(cl.value)}\s*\)\s*!=\s*0\s*\)\s*return\s+-22\s*;", launcher_body):
                        issues.append(f"Host launcher missing assume guard for {gdim} % {int(cl.value)} == 0 (node {nid})")
                elif cl.op == "ge":
                    expected_assume_return_pats.append(
                        rf"^if\s*\(\s*\(\s*{re.escape(gdim)}\s*\)\s*<\s*{int(cl.value)}\s*\)\s*return\s*;"
                    )
                    if not re.search(rf"if\s*\(\s*\(\s*{re.escape(gdim)}\s*\)\s*<\s*{int(cl.value)}\s*\)\s*return\s*;", kbody):
                        issues.append(f"Persistent megakernel missing kernel-entry assume guard for {gdim} >= {int(cl.value)} (node {nid})")
                    if not re.search(rf"if\s*\(\s*\(\s*{re.escape(gdim)}\s*\)\s*<\s*{int(cl.value)}\s*\)\s*return\s+-22\s*;", launcher_body):
                        issues.append(f"Host launcher missing assume guard for {gdim} >= {int(cl.value)} (node {nid})")
                # Check per-node fallback __global__ kernel entry guard as well
                fb_m = re.search(rf"\bbean_mega_fb_{re.escape(graph.name)}_{re.escape(nid)}\s*\([^)]*\)\s*\{{", clean)
                if fb_m is not None:
                    fb_b = _extract_brace_body(clean, fb_m.end() - 1) or ""
                    if cl.op == "mod":
                        if not re.search(rf"if\s*\(\s*\(\s*{re.escape(gdim)}\s*%\s*{int(cl.value)}\s*\)\s*!=\s*0\s*\)\s*return\s*;", fb_b):
                            issues.append(f"Fallback kernel bean_mega_fb_{graph.name}_{nid} missing assume guard for {gdim} % {int(cl.value)} == 0")
                    elif cl.op == "ge":
                        if not re.search(rf"if\s*\(\s*\(\s*{re.escape(gdim)}\s*\)\s*<\s*{int(cl.value)}\s*\)\s*return\s*;", fb_b):
                            issues.append(f"Fallback kernel bean_mega_fb_{graph.name}_{nid} missing assume guard for {gdim} >= {int(cl.value)}")

    # P0-3: Scan persistent kernel body for unauthorized early exits (`return`/`goto`)!
    kbody_exit_issues = _has_unauthorized_early_exit(
        kbody,
        allowed_return_patterns=(
            r"^if\s*\(\s*__bean_pt_valid\s*==\s*0\s*\)\s*return\s*;",
            r"^if\s*\(\s*__pt_(?:tot|cum)_u64_\d+\s*>\s*0xFFFFFFFFULL\s*-\s*__pt_c?add_\d+\s*\)\s*return\s*;",
        ) + tuple(expected_assume_return_pats),
        allowed_continue_patterns=(
            r"^if\s*\(\s*[A-Za-z_]\w*\s*<=\s*0\s*\)\s*continue\s*;",
            r"^if\s*\([^;]*==\s*nullptr[^;]*\)\s*continue\s*;",
            r"^if\s*\(\s*__pub\s*==\s*0u\s*\)\s*continue\s*;",
            r"^if\s*\(\s*__g\s*<\s*0\s*\|\|\s*__g\s*>=\s*__rg_num_groups\s*\)\s*continue\s*;",
            r"^if\s*\(\s*bean_mega_ld_acquire_u32\s*\(\s*&__bean_grp_cursor\[__g\]\s*\)\s*>=\s*\(\s*unsigned\s+int\s*\)\s*__rg_ntiles\[__g\]\s*\)\s*continue\s*;",
            r"^if\s*\(\s*__claimed_grp\s*<\s*0\s*(?:\|\|\s*__t_end\s*<=\s*__t_start\s*)?\)\s*continue\s*;",
        ),
        allowed_break_patterns=(
            r"^(?:default\s*:\s*)?break\s*;",
            r"^if\s*\(\s*__claimed_grp\s*==\s*-2\s*\)\s*break\s*;",
        ),
    )
    no_early_exit_ok = (len(kbody_exit_issues) == 0)
    issues.extend(kbody_exit_issues)

    def _c_grid(v: Any) -> str:
        return _norm_ws(str(v).strip().replace("cdiv(", "bean_mega_cdiv("))

    # Build expected counter -> (producer_nid, producer_grid_expr, producer_loop, producer_pt_loop) map
    cid_by_key: Dict[str, int] = {}
    cid_expected_grid_expr: Dict[int, str] = {}
    cid_prod_loop: Dict[int, Optional[MegaLayerLoop]] = {}
    cid_prod_pt_loop: Dict[int, Optional[MegaParamTableLoop]] = {}
    cid_pt_var_valid: Dict[int, str] = {}
    for e in edges_use:
        if e.kind == "tile_dep":
            key = f"{e.src_node}:{e.buffer}:{e.version}"
            if key not in cid_by_key:
                cid_by_key[key] = len(cid_by_key)
            cid = cid_by_key[key]
            g = resolved_grids[e.src_node]
            cid_expected_grid_expr[cid] = _norm_ws(f"(({_c_grid(g[0])}) * ({_c_grid(g[1])}) * ({_c_grid(g[2])}))")
            cid_prod_loop[cid] = loop_by_node.get(e.src_node)
            src_pt = pt_loop_by_node.get(e.src_node)
            dst_pt = pt_loop_by_node.get(e.dst_node)
            cid_prod_pt_loop[cid] = src_pt
            if src_pt is not None:
                if dst_pt is not None and src_pt.loop_id == dst_pt.loop_id and (not src_pt.parallel_entries):
                    if (
                        re.search(rf"unsigned\s+int\s+__pt_cum_{cid}\s*=\s*0u\s*;", kbody)
                        and (
                            re.search(rf"__pt_cum_{cid}\s*\+=\s*\(\s*unsigned\s+int\s*\)", kbody)
                            or re.search(rf"__pt_cum_u64_{cid}\s*\+=\s*__pt_cadd_{cid}", kbody)
                        )
                    ):
                        cid_pt_var_valid[cid] = f"__pt_cum_{cid}"
                else:
                    pv_t = f"__pi_{cid}"
                    tot_m = re.search(
                        rf"unsigned\s+(?:long\s+long\s+__pt_tot_u64_{cid}\s*=\s*0ULL|int\s+__pt_tot_{cid}\s*=\s*0u)\s*;\s*"
                        rf"for\s*\(\s*int\s+{re.escape(pv_t)}\s*=\s*0\s*;\s*{re.escape(pv_t)}\s*<\s*{re.escape(str(src_pt.num_params_dim))}\s*;\s*\+\+\s*{re.escape(pv_t)}\s*\)",
                        kbody,
                    )
                    if tot_m is not None and not _has_spurious_control_guard_before(kbody, tot_m.start()):
                        tot_blk = _extract_brace_body(kbody, tot_m.end())
                        if tot_blk is not None:
                            tb_in = _norm_ws(tot_blk[1:-1])
                            len_d = src_pt.length_dim_name
                            if (
                                f"const int {len_d} = {src_pt.lengths_buffer}[{pv_t}];" in tb_in
                                and f"if ({len_d} <= 0) continue;" in tb_in
                                and (
                                    (f"__pt_tot_{cid} +=" in tb_in)
                                    or (
                                        f"__pt_tot_u64_{cid} +=" in tb_in
                                        and f"unsigned int __pt_tot_{cid} = (unsigned int)__pt_tot_u64_{cid};" in _norm_ws(kbody)
                                    )
                                )
                            ):
                                cid_pt_var_valid[cid] = f"__pt_tot_{cid}"

    # Parse ALL sequential loops (`MegaLayerLoop` and `MegaParamTableLoop`) in region order
    # and partition `kbody` into ordered containers!
    # Container tuple: (src, in_lp, lv, cur_lp, cur_pt, pre_loop_waits_src)
    layer_loops_parsed: List[Dict[str, Any]] = []
    param_table_loops_parsed: List[Dict[str, Any]] = []
    pt_parsed_by_id: Dict[str, Dict[str, Any]] = {}
    pt_idx_by_id: Dict[str, int] = {pt.loop_id: i for i, pt in enumerate(ordered_pt_loops)}
    stage_containers: List[Tuple[str, bool, Optional[str], Optional[MegaLayerLoop], Optional[MegaParamTableLoop], str]] = []

    ordered_region_loops: List[Tuple[str, Any, Dict[str, Any]]] = []
    for reg in regions:
        if reg["loop_obj"] is not None:
            ordered_region_loops.append(("layer", reg["loop_obj"], reg))
        elif reg.get("pt_loop_obj") is not None:
            pt_r = reg["pt_loop_obj"]
            # In dynamic_ready/work_steal with parallel_entries=True, the region block itself IS
            # the unified parallel-entry loop (no outer `for(p_idx)` wrapping it), so keep it in the
            # normal container stream to be parsed directly by the region parser!
            if not (pt_r.parallel_entries and scheduling_mode in ("dynamic_ready", "work_steal")):
                ordered_region_loops.append(("param_table", pt_r, reg))

    if ordered_region_loops:
        cursor = 0
        lp_idx_ctr = 0
        for kind_lp, obj_lp, reg_lp in ordered_region_loops:
            if kind_lp == "layer":
                lp = obj_lp
                lp_idx = lp_idx_ctr
                lp_idx_ctr += 1
                carried_buf = lp.carried_out_buffer or lp.carried_in_buffer
                key = f"__layer_end_{lp.loop_id}:{carried_buf or 'carry'}:0"
                if key not in cid_by_key:
                    cid_by_key[key] = len(cid_by_key)
                l_cid = cid_by_key[key]
                ordered_body = [nid for nid in topo if nid in set(lp.body_node_ids)]
                last_g = resolved_grids[ordered_body[-1]]
                l_exp = _norm_ws(f"(({_c_grid(last_g[0])}) * ({_c_grid(last_g[1])}) * ({_c_grid(last_g[2])}))")

                lv = lp.layer_var
                nl = str(lp.num_layers_dim)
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

                seg_before = kbody[cursor:abs_lp_start]
                if seg_before.strip():
                    stage_containers.append((seg_before, False, None, None, None, ""))

                lbody = lbody_braced[1:-1]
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
                stage_containers.append((lbody_stages, True, lv, lp, None, ""))
                cursor = abs_lp_close
            else:
                # P2-12 + Addition 2: Independently parse bounded `MegaParamTableLoop`!
                pt = obj_lp
                pt_idx = pt_idx_by_id[pt.loop_id]
                pv = pt.param_var
                np_s = str(pt.num_params_dim)
                len_d = pt.length_dim_name
                norm_lb_host = _norm_ws(launcher_body)
                host_val_ok = (
                    f"if ({pt.lengths_buffer} == nullptr) return" in norm_lb_host
                    and all(f"if ({tb} == nullptr) return" in norm_lb_host for tb in pt.table_buffers)
                    and (
                        (not isinstance(pt.num_params_dim, str))
                        or (f"if ({np_s} <= 0) return" in norm_lb_host)
                    )
                )
                if not host_val_ok:
                    issues.append(f"ParamTableLoop {pt.loop_id!r} missing host launcher null/bound validation")

                # P0-2: Check lengths_buffer capacity guard in host launcher when shape[0] is concrete int
                lb_s0 = bmap[pt.lengths_buffer].shape[0]
                len_cap_ok = (len(bmap[pt.lengths_buffer].shape) == 1) and (
                    (not isinstance(lb_s0, int))
                    or (f"if ({np_s} > {lb_s0}) return" in norm_lb_host)
                )
                if not len_cap_ok:
                    issues.append(f"ParamTableLoop {pt.loop_id!r} missing lengths_buffer capacity check ({np_s} > {lb_s0})")

                num_pe_grps = len(reg_lp["groups"]) if pt.parallel_entries else 1
                all_lp_present = True
                all_len_guard = True
                all_null_guard = True
                all_pt_cont = True
                for pe_gi in range(num_pe_grps):
                    pt_re = re.search(
                        rf"for\s*\(\s*int\s+{re.escape(pv)}\s*=\s*0\s*;\s*{re.escape(pv)}\s*<\s*{re.escape(np_s)}\s*;\s*\+\+\s*{re.escape(pv)}\s*\)",
                        kbody[cursor:],
                    )
                    if pt_re is None:
                        issues.append(f"Missing bounded param-table loop {pt.loop_id!r} for({pv}=0; {pv}<{np_s}; ++{pv})")
                        all_lp_present = False
                        all_len_guard = False
                        all_null_guard = False
                        break
                    abs_pt_start = cursor + pt_re.start()
                    abs_pt_end_hdr = cursor + pt_re.end()
                    pt_braced = _extract_brace_body(kbody, abs_pt_end_hdr)
                    if pt_braced is None:
                        issues.append(f"Unbalanced braces in ParamTableLoop {pt.loop_id!r}")
                        all_lp_present = False
                        break
                    brace_open_abs = kbody.find("{", abs_pt_end_hdr)
                    abs_pt_close = brace_open_abs + len(pt_braced)

                    pre_waits_str = ""
                    if pt.parallel_entries:
                        # Outer `{ ... }` encloses external waits + `unsigned long long __pe_base = 0ULL;` + `for(pv...)`
                        prefix_seg = kbody[cursor:abs_pt_start]
                        open_stk: List[int] = []
                        for ci_p, ch_p in enumerate(prefix_seg):
                            if ch_p == "{":
                                open_stk.append(ci_p)
                            elif ch_p == "}":
                                if open_stk:
                                    open_stk.pop()
                        if not open_stk:
                            issues.append(f"Parallel-entry ParamTableLoop {pt.loop_id!r} missing enclosing stage block")
                            all_lp_present = False
                            break
                        outer_rel_open = open_stk[-1]
                        outer_abs_open = cursor + outer_rel_open
                        outer_blk = _extract_brace_body(kbody, outer_abs_open)
                        if outer_blk is None:
                            issues.append(f"Unbalanced outer block in parallel-entry ParamTableLoop {pt.loop_id!r}")
                            all_lp_present = False
                            break
                        lp_guarded = _has_spurious_control_guard_before(kbody, outer_abs_open) or _has_spurious_control_guard_before(kbody[outer_abs_open + 1 :], abs_pt_start - outer_abs_open - 1)
                        if lp_guarded:
                            issues.append(f"ParamTableLoop {pt.loop_id!r} is enclosed in a spurious control-flow guard")
                            all_lp_present = False
                        seg_before = kbody[cursor:outer_abs_open]
                        if seg_before.strip():
                            stage_containers.append((seg_before, False, None, None, None, ""))
                        pre_waits_str = kbody[outer_abs_open + 1 : abs_pt_start]
                        if "unsigned long long __pe_base = 0ULL;" not in _norm_ws(pre_waits_str):
                            issues.append(f"Parallel-entry ParamTableLoop {pt.loop_id!r} missing `unsigned long long __pe_base = 0ULL;`")
                            all_lp_present = False
                        next_cursor = outer_abs_open + len(outer_blk)
                    else:
                        lp_guarded = _has_spurious_control_guard_before(kbody, abs_pt_start)
                        if lp_guarded:
                            issues.append(f"ParamTableLoop {pt.loop_id!r} is enclosed in a spurious control-flow guard")
                            all_lp_present = False
                        seg_before = kbody[cursor:abs_pt_start]
                        if seg_before.strip():
                            stage_containers.append((seg_before, False, None, None, None, ""))
                        next_cursor = abs_pt_close

                    pt_body = pt_braced[1:-1]
                    first_blk_pos = pt_body.find("{")
                    pt_preamble = pt_body[:first_blk_pos] if first_blk_pos >= 0 else pt_body
                    norm_pre = _norm_ws(pt_preamble)
                    len_bind_ok = f"const int {len_d} = {pt.lengths_buffer}[{pv}];" in norm_pre
                    len_guard_ok = len_bind_ok and (f"if ({len_d} <= 0) continue;" in norm_pre)
                    if not len_guard_ok:
                        all_len_guard = False
                        issues.append(
                            f"ParamTableLoop {pt.loop_id!r} missing length binding/guard "
                            f"`const int {len_d} = {pt.lengths_buffer}[{pv}]; if ({len_d} <= 0) continue;`"
                        )
                    null_guard_ok = True
                    if pt.table_buffers:
                        null_continues = [
                            _norm_ws(m.group(1))
                            for m in re.finditer(r"if\s*\(([^;]+)\)\s*continue\s*;", pt_preamble)
                            if "nullptr" in m.group(1)
                        ]
                        if not null_continues:
                            null_guard_ok = False
                        else:
                            nc_joined = " || ".join(null_continues)
                            for tb in pt.table_buffers:
                                if f"{tb}[{pv}] == nullptr" not in nc_joined:
                                    null_guard_ok = False
                    if not null_guard_ok:
                        all_null_guard = False
                        issues.append(f"ParamTableLoop {pt.loop_id!r} missing per-entry nullptr guard for table_buffers")

                    # P0-3: Reject any unauthorized parameter-skipping `continue`!
                    for cm_pt in re.finditer(r"if\s*\(([^;]+)\)\s*continue\s*;", pt_preamble):
                        cond_s = _norm_ws(cm_pt.group(1))
                        is_len_c = (cond_s == f"{len_d} <= 0")
                        is_null_c = bool(pt.table_buffers) and all(
                            any(
                                re.fullmatch(rf"{re.escape(tb)}\[{re.escape(pv)}\]\s*==\s*nullptr", part.strip())
                                for tb in pt.table_buffers
                            )
                            for part in cond_s.split("||")
                            if part.strip()
                        ) and any(f"{tb}[{pv}] == nullptr" in cond_s for tb in pt.table_buffers)
                        if not (is_len_c or is_null_c):
                            all_pt_cont = False
                            issues.append(f"ParamTableLoop {pt.loop_id!r} contains unauthorized parameter-skipping continue: if ({cond_s}) continue;")
                    if re.search(r"(?:^|[;{}])\s*(?:continue|break)\s*;", pt_preamble):
                        all_pt_cont = False
                        issues.append(f"ParamTableLoop {pt.loop_id!r} contains unconditional continue/break in loop preamble")

                    stage_containers.append((pt_body, False, None, None, pt, pre_waits_str))
                    cursor = next_cursor

                rec = {
                    "loop_idx": pt_idx,
                    "loop_id": pt.loop_id,
                    "emitted_loop_present": all_lp_present,
                    "emitted_length_bound_guard": all_len_guard,
                    "emitted_null_entry_guard": all_null_guard,
                    "emitted_table_indexing_valid": True,
                    "emitted_host_validation": host_val_ok,
                    "emitted_lengths_capacity_checked": len_cap_ok,
                    "emitted_runtime_disjoint_checked": pt_runtime_disj_ok,
                    "emitted_overflow_guarded": pt_overflow_ok,
                    "emitted_no_param_skip_continue": all_pt_cont,
                }
                param_table_loops_parsed.append(rec)
                pt_parsed_by_id[pt.loop_id] = rec

        seg_after = kbody[cursor:]
        if seg_after.strip():
            stage_containers.append((seg_after, False, None, None, None, ""))
    else:
        stage_containers.append((kbody, False, None, None, None, ""))

    layer_loop_parsed: Optional[Dict[str, Any]] = layer_loops_parsed[0] if layer_loops_parsed else None

    # 3. Exhaustive audit of per-node fallback kernels `bean_mega_fb_<graph.name>_<nid>` (Audit Findings 2 & 3)
    #    Verifies exact ABI parameters, grid expressions, tile coordinate unpacking, complete
    #    `_tile(...)` operand/binding correspondence, AND (for param-table nodes) full on-device
    #    pairwise disjointness prologue value-flow!
    fallback_valid_by_nid: Dict[str, bool] = {}
    fallback_pt_disjoint_ok_by_loop: Dict[str, bool] = {pt.loop_id: True for pt in ordered_pt_loops}
    for nid in topo:
        n = nmap[nid]
        _, km_fb = tile_modules[n.op_name]
        is_in_loop_fb = nid in loop_by_node
        lp_var_fb = "layer" if is_in_loop_fb else None
        fb_re = re.search(
            rf"__global__\s+void\s+__launch_bounds__\(\s*(\d+)\s*(?:,\s*\d+\s*)?\)\s*bean_mega_fb_{re.escape(graph.name)}_{re.escape(nid)}\s*\(",
            clean,
        )
        fb_ok = False
        if fb_re is not None and int(fb_re.group(1)) == parsed_bt:
            fb_par = _extract_balanced_parens(clean, fb_re.end() - 1)
            if fb_par is not None:
                fb_blk = _extract_brace_body(clean, fb_par[1] + 1)
                if fb_blk is not None:
                    fb_in = fb_blk[1:-1]
                    if nid in pt_loop_by_node:
                        pt_fb = pt_loop_by_node[nid]
                        pv_fb = pt_fb.param_var
                        np_fb = str(pt_fb.num_params_dim)
                        len_d_fb = pt_fb.length_dim_name
                        # Finding 3: Fallback kernel MUST enforce full on-device pairwise disjointness prologue!
                        fb_pt_ok, fb_pt_iss = _check_kernel_pt_disjoint_prologue(
                            fb_in, [pt_fb], bmap, kernel_label=f"Fallback kernel bean_mega_fb_{graph.name}_{nid}"
                        )
                        if not fb_pt_ok:
                            fallback_pt_disjoint_ok_by_loop[pt_fb.loop_id] = False
                            issues.extend(fb_pt_iss)
                        m_pt_fb = re.search(
                            rf"for\s*\(\s*int\s+{re.escape(pv_fb)}\s*=\s*0\s*;\s*{re.escape(pv_fb)}\s*<\s*{re.escape(np_fb)}\s*;\s*\+\+\s*{re.escape(pv_fb)}\s*\)",
                            fb_in,
                        )
                        if fb_pt_ok and m_pt_fb is not None and not _has_spurious_control_guard_before(fb_in, m_pt_fb.start()):
                            pt_fb_blk = _extract_brace_body(fb_in, m_pt_fb.end())
                            if pt_fb_blk is not None:
                                pt_fb_norm = _norm_ws(pt_fb_blk)
                                # Verify length binding, length <= 0 guard, grid expressions, and ntiles
                                m_gx_fb = re.search(r"const\s+int\s+__gx\s*=\s*([^;]+);", pt_fb_blk)
                                m_gy_fb = re.search(r"const\s+int\s+__gy\s*=\s*([^;]+);", pt_fb_blk)
                                m_gz_fb = re.search(r"const\s+int\s+__gz\s*=\s*([^;]+);", pt_fb_blk)
                                g_exp_fb = resolved_grids[nid]
                                def _fb_grid_eq(got_expr: str, exp_val: Any) -> bool:
                                    exp_c = str(exp_val).strip().replace("cdiv(", "bean_mega_cdiv(")
                                    a_ast = _parse_cpp_expr(got_expr)
                                    b_ast = _parse_cpp_expr(exp_c)
                                    if a_ast is not None and b_ast is not None:
                                        return _cpp_ast_eq(a_ast, b_ast)
                                    return _norm_ws(got_expr) == _norm_ws(exp_c)

                                fb_grid_ok = (
                                    m_gx_fb is not None and m_gy_fb is not None and m_gz_fb is not None
                                    and _fb_grid_eq(m_gx_fb.group(1), g_exp_fb[0])
                                    and _fb_grid_eq(m_gy_fb.group(1), g_exp_fb[1])
                                    and _fb_grid_eq(m_gz_fb.group(1), g_exp_fb[2])
                                    and "const int __ntiles = __gx * __gy * __gz;" in pt_fb_norm
                                    and f"const int {len_d_fb} = {pt_fb.lengths_buffer}[{pv_fb}];" in pt_fb_norm
                                    and f"if ({len_d_fb} <= 0) continue;" in pt_fb_norm
                                )
                                m_tl_fb = re.search(
                                    r"for\s*\(\s*int\s+__tlin\s*=\s*\(\s*int\s*\)\s*blockIdx\.x\s*;\s*__tlin\s*<\s*__ntiles\s*;\s*__tlin\s*\+=\s*\(\s*int\s*\)\s*gridDim\.x\s*\)",
                                    pt_fb_blk,
                                )
                                if fb_grid_ok and m_tl_fb is not None:
                                    tl_fb_blk = _extract_brace_body(pt_fb_blk, m_tl_fb.end())
                                    if tl_fb_blk is not None:
                                        tl_in = tl_fb_blk[1:-1]
                                        tl_norm = _norm_ws(tl_in)
                                        fb_coords_ok = (
                                            "const int __tx = __tlin % __gx;" in tl_norm
                                            and "const int __ty = (__tlin / __gx) % __gy;" in tl_norm
                                            and "const int __tz = __tlin / (__gx * __gy);" in tl_norm
                                        )
                                        cm_fb = re.search(rf"\b{re.escape(n.op_name)}_tile\s*\(", tl_in)
                                        if fb_coords_ok and cm_fb is not None and not _has_spurious_control_guard_before(tl_in, cm_fb.start()):
                                            # Finding 2: Compare EVERY actual fallback tile argument against graph bindings!
                                            call_par = _extract_balanced_parens(tl_in, cm_fb.end() - 1)
                                            if call_par is not None:
                                                actual_fb_args = [_norm_ws(a) for a in _split_top_level_args(call_par[0])]
                                                exp_fb_call = _emit_tile_call_args(
                                                    n, km_fb, bmap, None, "__tx", "__ty", "__tz", "__bean_fb_smem", param_var=pv_fb
                                                )
                                                exp_fb_args = [_norm_ws(a) for a in _split_top_level_args(exp_fb_call)]
                                                if actual_fb_args == exp_fb_args:
                                                    fb_ok = True
                                                else:
                                                    fallback_pt_disjoint_ok_by_loop[pt_fb.loop_id] = False
                                                    issues.append(
                                                        f"Fallback kernel bean_mega_fb_{graph.name}_{nid} tile call arguments "
                                                        f"mismatch graph bindings: got {actual_fb_args!r}, expected {exp_fb_args!r}"
                                                    )
                    else:
                        cm_fb = re.search(rf"\b{re.escape(n.op_name)}_tile\s*\(", fb_in)
                        if cm_fb is not None and not _has_spurious_control_guard_before(fb_in, cm_fb.start()):
                            call_par = _extract_balanced_parens(fb_in, cm_fb.end() - 1)
                            if call_par is not None:
                                actual_fb_args = [_norm_ws(a) for a in _split_top_level_args(call_par[0])]
                                exp_fb_call = _emit_tile_call_args(
                                    n, km_fb, bmap, lp_var_fb, "(int)blockIdx.x", "(int)blockIdx.y", "(int)blockIdx.z", "__bean_fb_smem"
                                )
                                exp_fb_args = [_norm_ws(a) for a in _split_top_level_args(exp_fb_call)]
                                if actual_fb_args == exp_fb_args:
                                    fb_ok = True
                                else:
                                    issues.append(
                                        f"Fallback kernel bean_mega_fb_{graph.name}_{nid} tile call arguments "
                                        f"mismatch graph bindings: got {actual_fb_args!r}, expected {exp_fb_args!r}"
                                    )
        if not fb_ok:
            if nid in pt_loop_by_node:
                fallback_pt_disjoint_ok_by_loop[pt_loop_by_node[nid].loop_id] = False
            issues.append(f"Fallback kernel bean_mega_fb_{graph.name}_{nid} failed strict argument/grid/guard audit")
        fallback_valid_by_nid[nid] = fb_ok

    # 4. Parse every stage block (static/fallback) OR unified region block (dynamic_ready/work_steal)
    #    including P1-9 SMEM handoff variants & P1-10 ready-queue / work-steal invariants!
    expected_nodes_by_sig: Dict[Tuple[str, str], List[str]] = {}
    smem_variant_meta: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
    for nid in topo:
        n = nmap[nid]
        _, km = tile_modules[n.op_name]
        lp_n = loop_by_node.get(nid)
        pt_n = pt_loop_by_node.get(nid)
        lv = lp_n.layer_var if lp_n is not None else None
        pv = pt_n.param_var if pt_n is not None else None
        # Standard GMEM tile signature
        full_expected = _emit_tile_call_args(
            n, km, bmap, lv, "__tx", "__ty", "__tz", "__bean_mega_smem", param_var=pv
        )
        exp_args = [_norm_ws(a) for a in _split_top_level_args(full_expected)]
        sig_key = (n.op_name, "|".join(exp_args[:-4]))
        expected_nodes_by_sig.setdefault(sig_key, []).append(nid)
        # Expected P1-9 / P1-12 SMEM-handoff tile signature (when eligible)
        if expected_node_param_smem and nid in expected_node_param_smem:
            pmap = expected_node_param_smem[nid]
            sorted_ps = tuple(sorted(pmap.keys()))
            mode_map = {p: str(pmap[p].get("packing_mode", "flat_1d")) for p in sorted_ps}
            var_base = f"{n.op_name}__smem_{'_'.join(sorted_ps)}"
            # Check both default `var_base` and collision-disambiguated `var_base__2d`
            km_sm = _rewrite_km_for_smem_handoff(km, sorted_ps, smem_param_modes=mode_map)
            full_sm = _emit_tile_call_args(
                n, km_sm, bmap, lv, "__tx", "__ty", "__tz", "__bean_mega_smem", smem_param_map=pmap
            )
            exp_sm_args = [_norm_ws(a) for a in _split_top_level_args(full_sm)]
            for vb_cand in (var_base, f"{var_base}__2d"):
                smem_variant_meta[vb_cand] = (n.op_name, sorted_ps)
                sm_sig_key = (vb_cand, "|".join(exp_sm_args[:-4]))
                expected_nodes_by_sig.setdefault(sm_sig_key, []).append(nid)

    parsed_stages: List[Dict[str, Any]] = []
    matched_nids: Set[str] = set()
    parsed_smem_variants: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
    exec_order = 0

    def _parse_waits(src_seg: str, in_lp_flag: bool, lv_name: Optional[str], ctx_label: str) -> List[Tuple[int, str]]:
        out_waits: List[Tuple[int, str]] = []
        for wm in re.finditer(r"bean_mega_wait_counter\s*\(", src_seg):
            if _has_spurious_control_guard_before(src_seg, wm.start()):
                issues.append(f"{ctx_label} wraps bean_mega_wait_counter in spurious control guard")
                continue
            wpar = _extract_balanced_parens(src_seg, wm.end() - 1)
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
            pt_var = cid_pt_var_valid.get(cid)
            if pt_var is not None and _cpp_wait_target_matches(wargs[2], "1", pt_var):
                out_waits.append((cid, "one"))
            elif _cpp_wait_target_matches(wargs[2], "1", exp_g):
                out_waits.append((cid, "one"))
            elif in_lp_flag and lv_name and _cpp_wait_target_matches(wargs[2], f"({lv_name} + 1)", exp_g):
                out_waits.append((cid, "layer_plus_one"))
            elif prod_lp is not None and _cpp_wait_target_matches(wargs[2], str(prod_lp.num_layers_dim), exp_g):
                out_waits.append((cid, "prev_loop_total"))
            else:
                issues.append(f"{ctx_label} wait counter {cid} has invalid target expression: {wargs[2]!r}")
        return out_waits

    def _parse_inner_node_block(
        ib_inner: str,
        *,
        parent_guarded: bool,
        in_lp_flag: bool,
        cur_lp_obj: Optional[MegaLayerLoop],
        gx_s: str,
        gy_s: str,
        gz_s: str,
        tile_loop_ok: bool,
        coords_unpack_ok: bool,
        emitted_waits: List[Tuple[int, str]],
        fusion_gid_parsed: int,
        rq_publish_gids: List[int],
        rq_has_fence: bool,
    ) -> None:
        nonlocal exec_order
        cm = re.search(r"\b([A-Za-z_]\w*)_tile\s*\(", ib_inner)
        if cm is None:
            return
        fn_called = cm.group(1)
        call_guarded = parent_guarded or _has_spurious_control_guard_before(ib_inner, cm.start())
        if call_guarded:
            issues.append(f"Tile call {fn_called}_tile in stage {exec_order} is enclosed in a spurious control guard")
        cpar = _extract_balanced_parens(ib_inner, cm.end() - 1)
        if cpar is None:
            return
        call_args = [_norm_ws(a) for a in _split_top_level_args(cpar[0])]
        if len(call_args) < 4:
            issues.append(f"Tile call {fn_called}_tile has fewer than 4 args")
            return
        prefix_args = call_args[:-4]
        tail4 = call_args[-4:]
        coords_ok = coords_unpack_ok and (tail4 == ["__tx", "__ty", "__tz", "__bean_mega_smem"])

        # Extract any P1-9 SMEM handoff pointer offsets `reinterpret_cast<...>(__bean_mega_smem + <off>)`
        emitted_smem_offs: List[int] = []
        for pa in prefix_args:
            for m_so in re.finditer(r"__bean_mega_smem\s*\+\s*(\d+)", pa):
                emitted_smem_offs.append(int(m_so.group(1)))

        # Resolve original op_name (stripping `__smem_<params>` suffix when present)
        if fn_called in smem_variant_meta:
            orig_op_called, smem_ps = smem_variant_meta[fn_called]
            parsed_smem_variants[fn_called] = (orig_op_called, smem_ps)
        elif "__smem_" in fn_called:
            orig_op_called = fn_called.split("__smem_", 1)[0]
            raw_ps = tuple(p for p in fn_called.split("__smem_", 1)[1].split("_") if p)
            parsed_smem_variants[fn_called] = (orig_op_called, raw_ps)
        else:
            orig_op_called = fn_called

        sig_key = (fn_called, "|".join(prefix_args))
        cand_nids = [nid for nid in expected_nodes_by_sig.get(sig_key, []) if nid not in matched_nids]
        call_args_ok = True
        if cand_nids:
            nid = cand_nids[0]
        else:
            op_cands = [nid for nid in topo if nmap[nid].op_name == orig_op_called and nid not in matched_nids]
            if not op_cands:
                issues.append(f"Unmatched tile invocation {fn_called}_tile in stage {exec_order}")
                return
            nid = op_cands[0]
            call_args_ok = False
            issues.append(f"Node {nid} call arguments for {fn_called}_tile do not match expected graph/SMEM bindings")
            if nid in pt_loop_by_node and pt_loop_by_node[nid].loop_id in pt_parsed_by_id:
                pt_parsed_by_id[pt_loop_by_node[nid].loop_id]["emitted_table_indexing_valid"] = False

        matched_nids.add(nid)
        exp_g = resolved_grids[nid]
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
        post_tile_barrier_ok = bool(sync_m is not None and not _has_spurious_control_guard_before(after_call, sync_m.start()))
        if not post_tile_barrier_ok:
            node_tile_loop_ok = False
            call_guarded = True
            issues.append(f"Node {nid} missing unguarded __syncthreads() barrier after tile invocation")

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
            if lp_p["barrier_counter_id"] in emitted_signals and cur_lp_obj is not None and lp_p["loop_id"] == cur_lp_obj.loop_id:
                lp_p["emitted_layer_barrier_signal"] = True

        parsed_stages.append({
            "exec_order": exec_order,
            "node_id": nid,
            "op_name": orig_op_called,
            "called_fn": fn_called,
            "in_layer_loop": in_lp_flag,
            "tile_loop_covers_all_tiles": node_tile_loop_ok,
            "coords_match_tile_lin": coords_ok,
            "call_args_match_graph": call_args_ok,
            "no_spurious_control_guards": (not call_guarded),
            "fallback_kernel_valid": bool(fallback_valid_by_nid.get(nid, False)),
            "emitted_waits": emitted_waits,
            "emitted_signals": emitted_signals,
            "emitted_smem_handoff_offs": emitted_smem_offs,
            "emitted_post_tile_barrier": post_tile_barrier_ok,
            "emitted_ready_queue_publish": list(rq_publish_gids),
            "emitted_release_fence": bool(rq_has_fence),
            "fusion_group_id": int(fusion_gid_parsed),
            "emitted_no_early_exit": bool(no_early_exit_ok),
            "emitted_launch_geom_valid": bool(launch_geom_ok),
            "emitted_tile_claim_complete": bool(node_tile_loop_ok),
            "emitted_scheduler_transition_valid": bool(rq_has_fence),
        })
        exec_order += 1

    # Mode-specific stage/region parsing
    parsed_rq_spec: Optional[Dict[str, Any]] = None
    parsed_claim_chunk_size = 1
    if scheduling_mode in ("static", "fallback_multikernel"):
        global_fg_counter = 0
        for cont_src, in_lp, lv, cur_lp, cur_pt, pre_waits_src in stage_containers:
            is_pe_pt = bool(cur_pt is not None and cur_pt.parallel_entries)
            outer_waits = _parse_waits(pre_waits_src, in_lp, lv, f"Parallel-entry loop {cur_pt.loop_id!r}") if pre_waits_src else []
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
                pe_ok = True
                if is_pe_pt:
                    norm_blk = _norm_ws(blk_inner)
                    pe_rem_ok = "const unsigned long long __pe_rem = __pe_base % (unsigned long long)gridDim.x;" in norm_blk
                    pe_first_ok = (
                        "const int __pe_first = (int)(((unsigned long long)blockIdx.x + (unsigned long long)gridDim.x - __pe_rem) % (unsigned long long)gridDim.x);"
                        in norm_blk
                    )
                    pe_adv_ok = "__pe_base += (unsigned long long)__ntiles;" in norm_blk
                    loop_m = re.search(
                        r"for\s*\(\s*int\s+__tlin\s*=\s*__pe_first\s*;\s*__tlin\s*<\s*__ntiles\s*;\s*__tlin\s*\+=\s*\(\s*int\s*\)\s*gridDim\.x\s*\)",
                        blk_inner,
                    )
                    if not (pe_rem_ok and pe_first_ok and pe_adv_ok and loop_m is not None):
                        pe_ok = False
                        issues.append(
                            f"Parallel-entry stage block {exec_order} missing exact global-grid-stride dispatch "
                            f"(__pe_rem / __pe_first / __pe_base += __ntiles)"
                        )
                        if loop_m is None:
                            continue
                else:
                    loop_m = re.search(
                        r"for\s*\(\s*int\s+__tlin\s*=\s*\(\s*int\s*\)\s*blockIdx\.x\s*;\s*__tlin\s*<\s*__ntiles\s*;\s*__tlin\s*\+=\s*\(\s*int\s*\)\s*gridDim\.x\s*\)",
                        blk_inner,
                    )
                    if loop_m is None:
                        issues.append(f"Stage block {exec_order} missing valid static tile dispatch loop")
                        continue
                dispatch_guarded = stage_guarded or _has_spurious_control_guard_before(blk_inner, loop_m.start())
                loop_body_braced = _extract_brace_body(blk_inner, loop_m.end())
                if loop_body_braced is None:
                    issues.append(f"Stage block {exec_order} unbalanced tile loop braces")
                    continue
                pre_loop = blk_inner[: loop_m.start()]
                loop_body = loop_body_braced[1:-1]
                norm_lb = _norm_ws(loop_body)
                coords_unpack_ok = (
                    "const int __tx = __tlin % __gx;" in norm_lb
                    and "const int __ty = (__tlin / __gx) % __gy;" in norm_lb
                    and "const int __tz = __tlin / (__gx * __gy);" in norm_lb
                )
                # P0-3: Reject constant/overwritten tile coordinates or loop index inside dispatch loop!
                stripped_coords = re.sub(
                    r"(?:const\s+)?int\s+(?:__t[xyz]|__g[xyz]|__tlin)\s*=\s*[^;]+;", "", loop_body
                )
                if re.search(r"\b(?:__tlin|__tx|__ty|__tz|__gx|__gy|__gz|__ntiles|__pe_base|__pe_rem|__pe_first)\s*(?:(?<![=!<>])=(?!=)|\+=|-=|\*=|/=|\+\+|--)", stripped_coords):
                    coords_unpack_ok = False
                    issues.append(f"Stage block {exec_order} mutates tile dispatch variable/coordinate inside loop body")
                emitted_waits = list(outer_waits) + _parse_waits(pre_loop, in_lp, lv, f"Stage block {exec_order}")
                inner_blocks = _extract_top_level_brace_blocks(loop_body)
                fg_id = global_fg_counter
                global_fg_counter += 1
                for ibs, _ibe, iblk in inner_blocks:
                    ib_guarded = dispatch_guarded or _has_spurious_control_guard_before(loop_body, ibs)
                    _parse_inner_node_block(
                        iblk[1:-1],
                        parent_guarded=ib_guarded,
                        in_lp_flag=in_lp,
                        cur_lp_obj=cur_lp,
                        gx_s=gx_s,
                        gy_s=gy_s,
                        gz_s=gz_s,
                        tile_loop_ok=(not dispatch_guarded) and pe_ok,
                        coords_unpack_ok=coords_unpack_ok,
                        emitted_waits=emitted_waits,
                        fusion_gid_parsed=fg_id,
                        rq_publish_gids=[],
                        rq_has_fence=True,
                    )
    else:
        # P1-10 + Additions 2 & 4: Parse unified DAG-wide `dynamic_ready` OR distinct `work_steal` regions
        # with chunked tile claims (`claim_chunk_size`) AND optional parallel-entry param-table loops!
        rq_groups_parsed: List[Dict[str, Any]] = []
        rq_all_caps_ok = True
        rq_total_cap = 0
        rq_all_structure_ok = True
        rq_all_ws_distinct_ok = (scheduling_mode == "work_steal") and has_ws_helpers
        rq_ws_lanes = 0
        reg_cursor = 0

        for cont_src, in_lp, lv, cur_lp, _cur_pt, _pre_waits_src in stage_containers:
            for bs, _be, blk in _extract_top_level_brace_blocks(cont_src):
                stage_guarded = _has_spurious_control_guard_before(cont_src, bs)
                blk_inner = blk[1:-1]
                m_ng = re.search(r"const\s+int\s+__rg_num_groups\s*=\s*(\d+)\s*;", blk_inner)
                m_qc = re.search(r"const\s+int\s+__rg_q_cap\s*=\s*(\d+)\s*;", blk_inner)
                if not (m_ng and m_qc):
                    continue
                if reg_cursor >= len(regions):
                    issues.append(f"Extra unexpected region block in emitted CUDA (expected {len(regions)})")
                    rq_all_structure_ok = False
                    continue
                reg = regions[reg_cursor]
                reg_cursor += 1
                pt_reg = reg.get("pt_loop_obj")
                is_pe_reg = bool(pt_reg is not None and pt_reg.parallel_entries)
                exp_G = len(reg["groups"])
                parsed_G = int(m_ng.group(1))
                parsed_q_cap = int(m_qc.group(1))
                if parsed_G != exp_G:
                    issues.append(f"Region {reg['region_idx']} __rg_num_groups={parsed_G} != expected {exp_G}")
                    rq_all_structure_ok = False
                if parsed_q_cap < parsed_G:
                    issues.append(f"Region {reg['region_idx']} __rg_q_cap={parsed_q_cap} < __rg_num_groups={parsed_G}")
                    rq_all_caps_ok = False
                rq_total_cap += parsed_q_cap

                # Addition 4: Parse chunk size (`const int __claim_chunk = <k>;`, k >= 1)
                m_chk = re.search(r"const\s+int\s+__claim_chunk\s*=\s*(-?\d+)\s*;", blk_inner)
                uses_chunked = (m_chk is not None)
                if uses_chunked:
                    chunk_val = int(m_chk.group(1))
                    if chunk_val < 1:
                        rq_all_structure_ok = False
                        issues.append(f"Region {reg['region_idx']} invalid __claim_chunk={chunk_val} (must be >= 1)")
                    else:
                        parsed_claim_chunk_size = max(parsed_claim_chunk_size, chunk_val)
                else:
                    chunk_val = 1

                init_indegs_p = _parse_int_array_init(blk_inner, "__rg_init_indeg")
                if init_indegs_p is None or len(init_indegs_p) != exp_G:
                    issues.append(f"Region {reg['region_idx']} malformed __rg_init_indeg array")
                    rq_all_structure_ok = False
                    continue

                gx_arr_p: Optional[List[str]] = None
                gy_arr_p: Optional[List[str]] = None
                gz_arr_p: Optional[List[str]] = None
                if is_pe_reg:
                    # Audit parallel-entry tile-sum loop inside `if (threadIdx.x == 0)`
                    assert pt_reg is not None
                    pv = pt_reg.param_var
                    np_s = str(pt_reg.num_params_dim)
                    len_d = pt_reg.length_dim_name
                    norm_lb_host = _norm_ws(launcher_body)
                    host_val_ok = (
                        f"if ({pt_reg.lengths_buffer} == nullptr) return" in norm_lb_host
                        and all(f"if ({tb} == nullptr) return" in norm_lb_host for tb in pt_reg.table_buffers)
                        and ((not isinstance(pt_reg.num_params_dim, str)) or (f"if ({np_s} <= 0) return" in norm_lb_host))
                    )
                    if not host_val_ok:
                        issues.append(f"ParamTableLoop {pt_reg.loop_id!r} missing host launcher null/bound validation")
                    lb_s0 = bmap[pt_reg.lengths_buffer].shape[0]
                    len_cap_ok = (len(bmap[pt_reg.lengths_buffer].shape) == 1) and (
                        (not isinstance(lb_s0, int)) or (f"if ({np_s} > {lb_s0}) return" in norm_lb_host)
                    )
                    if not len_cap_ok:
                        issues.append(f"ParamTableLoop {pt_reg.loop_id!r} missing lengths_buffer capacity check")

                    pe_sum_re = re.search(
                        rf"for\s*\(\s*int\s+{re.escape(pv)}\s*=\s*0\s*;\s*{re.escape(pv)}\s*<\s*{re.escape(np_s)}\s*;\s*\+\+\s*{re.escape(pv)}\s*\)",
                        blk_inner,
                    )
                    pe_sum_ok = False
                    pe_len_ok = False
                    pe_null_ok = True
                    pe_cont_ok = True
                    if pe_sum_re is None:
                        issues.append(f"Parallel-entry ParamTableLoop {pt_reg.loop_id!r} missing tile-sum loop over {pv}")
                    else:
                        pe_sum_blk = _extract_brace_body(blk_inner, pe_sum_re.end())
                        if pe_sum_blk is not None:
                            pe_sum_in = pe_sum_blk[1:-1]
                            norm_ps = _norm_ws(pe_sum_in)
                            pe_len_ok = (
                                f"const int {len_d} = {pt_reg.lengths_buffer}[{pv}];" in norm_ps
                                and f"if ({len_d} <= 0) continue;" in norm_ps
                            )
                            if not pe_len_ok:
                                issues.append(f"Parallel-entry ParamTableLoop {pt_reg.loop_id!r} missing length guard in tile-sum loop")
                            if pt_reg.table_buffers:
                                nc_list = [
                                    _norm_ws(m.group(1))
                                    for m in re.finditer(r"if\s*\(([^;]+)\)\s*continue\s*;", pe_sum_in)
                                    if "nullptr" in m.group(1)
                                ]
                                nc_j = " || ".join(nc_list)
                                if not nc_list or any(f"{tb}[{pv}] == nullptr" not in nc_j for tb in pt_reg.table_buffers):
                                    pe_null_ok = False
                                    issues.append(f"Parallel-entry ParamTableLoop {pt_reg.loop_id!r} missing nullptr guard in tile-sum loop")
                            for cm_pt in re.finditer(r"if\s*\(([^;]+)\)\s*continue\s*;", pe_sum_in):
                                cond_s = _norm_ws(cm_pt.group(1))
                                is_lc = (cond_s == f"{len_d} <= 0")
                                is_nc = bool(pt_reg.table_buffers) and all(
                                    any(re.fullmatch(rf"{re.escape(tb)}\[{re.escape(pv)}\]\s*==\s*nullptr", p.strip()) for tb in pt_reg.table_buffers)
                                    for p in cond_s.split("||") if p.strip()
                                ) and any(f"{tb}[{pv}] == nullptr" in cond_s for tb in pt_reg.table_buffers)
                                if not (is_lc or is_nc):
                                    pe_cont_ok = False
                                    issues.append(f"Parallel-entry ParamTableLoop {pt_reg.loop_id!r} unauthorized continue: if ({cond_s}) continue;")
                            # Check exact `__rg_ntiles[gi] += (gx) * (gy) * (gz);` for every group
                            pe_sum_ok = True
                            for gi_s, grp_s in enumerate(reg["groups"]):
                                g_exp = resolved_grids[grp_s[0]]
                                exp_add = _norm_ws(f"__rg_ntiles[{gi_s}] += ({_c_grid(g_exp[0])}) * ({_c_grid(g_exp[1])}) * ({_c_grid(g_exp[2])});")
                                if exp_add not in norm_ps:
                                    pe_sum_ok = False
                                    issues.append(f"Parallel-entry ParamTableLoop {pt_reg.loop_id!r} group {gi_s} tile-sum mismatch (expected {exp_add!r})")
                    pe_rec = {
                        "loop_idx": pt_idx_by_id[pt_reg.loop_id],
                        "loop_id": pt_reg.loop_id,
                        "emitted_loop_present": pe_sum_ok,
                        "emitted_length_bound_guard": pe_len_ok,
                        "emitted_null_entry_guard": pe_null_ok,
                        "emitted_table_indexing_valid": True,
                        "emitted_host_validation": host_val_ok,
                        "emitted_lengths_capacity_checked": len_cap_ok,
                        "emitted_runtime_disjoint_checked": pt_runtime_disj_ok,
                        "emitted_overflow_guarded": pt_overflow_ok,
                        "emitted_no_param_skip_continue": pe_cont_ok,
                    }
                    param_table_loops_parsed.append(pe_rec)
                    pt_parsed_by_id[pt_reg.loop_id] = pe_rec
                    if not (pe_sum_ok and pe_len_ok and pe_null_ok and pe_cont_ok):
                        rq_all_structure_ok = False
                else:
                    gx_arr_p = _parse_expr_array_init(blk_inner, "__rg_gx")
                    gy_arr_p = _parse_expr_array_init(blk_inner, "__rg_gy")
                    gz_arr_p = _parse_expr_array_init(blk_inner, "__rg_gz")
                    if (
                        gx_arr_p is None or len(gx_arr_p) != exp_G
                        or gy_arr_p is None or len(gy_arr_p) != exp_G
                        or gz_arr_p is None or len(gz_arr_p) != exp_G
                    ):
                        issues.append(f"Region {reg['region_idx']} malformed __rg_g{{x,y,z}} arrays")
                        rq_all_structure_ok = False
                        continue

                loop_m = re.search(r"for\s*\(\s*;\s*;\s*\)", blk_inner)
                if loop_m is None:
                    issues.append(f"Region {reg['region_idx']} missing persistent worker loop for(;;)")
                    rq_all_structure_ok = False
                    continue
                dispatch_guarded = stage_guarded or _has_spurious_control_guard_before(blk_inner, loop_m.start())
                loop_body_braced = _extract_brace_body(blk_inner, loop_m.end())
                if loop_body_braced is None:
                    issues.append(f"Region {reg['region_idx']} unbalanced persistent loop braces")
                    rq_all_structure_ok = False
                    continue
                pre_loop = blk_inner[: loop_m.start()]
                loop_body = loop_body_braced[1:-1]
                norm_lb = _norm_ws(loop_body)

                # External cross-region waits before the persistent worker loop
                emitted_xregion_waits = _parse_waits(pre_loop, in_lp, lv, f"Region {reg['region_idx']}")

                # Check mode-specific claim structure & CTA-uniform convergence
                q_arr_name = "__bean_ready_q" if scheduling_mode == "dynamic_ready" else "__bean_ws_ready_q"
                q_tail_name = "__bean_q_tail" if scheduling_mode == "dynamic_ready" else "__bean_ws_q_tail"
                if uses_chunked:
                    has_uniform_exit = (
                        "bean_mega_ld_acquire_u32(__bean_total_groups_done) >= (unsigned int)__rg_num_groups" in norm_lb
                        and "if (__claimed_grp == -2) break;" in norm_lb
                        and "if (__claimed_grp < 0 || __t_end <= __t_start) continue;" in norm_lb
                        and "int __t_start = __smem_claimed_tile;" in norm_lb
                        and "int __t_end = __smem_claimed_end;" in norm_lb
                    )
                else:
                    has_uniform_exit = (
                        "bean_mega_ld_acquire_u32(__bean_total_groups_done) >= (unsigned int)__rg_num_groups" in norm_lb
                        and "if (__claimed_grp == -2) break;" in norm_lb
                        and "if (__claimed_grp < 0) continue;" in norm_lb
                    )
                coords_unpack_ok = (
                    "const int __tx = __tlin % __gx;" in norm_lb
                    and "const int __ty = (__tlin / __gx) % __gy;" in norm_lb
                    and "const int __tz = __tlin / (__gx * __gy);" in norm_lb
                )
                # P0-3 + Addition 4: Reject constant/overwritten tile coordinates or chunk bounds!
                if not is_pe_reg:
                    stripped_coords = re.sub(
                        r"(?:const\s+)?int\s+(?:__t[xyz]|__g[xyz]|__tlin|__t_start|__t_end)\s*=\s*[^;]+;", "", loop_body
                    )
                    if re.search(r"\b(?:__tlin|__tx|__ty|__tz|__gx|__gy|__gz|__ntiles|__t_start|__t_end|__claim_chunk)\s*(?:(?<![=!<>])=(?!=)|\+=|-=|\*=|/=|\+\+|--)", stripped_coords):
                        coords_unpack_ok = False
                        issues.append(f"Region {reg['region_idx']} mutates tile dispatch variable/coordinate/chunk bound inside loop body")
                else:
                    stripped_pe = re.sub(
                        r"(?:const\s+)?int\s+(?:__t[xyz]|__tlin_g|__t_start|__t_end)\s*=\s*[^;]+;", "", loop_body
                    )
                    if re.search(r"\b(?:__tlin_g|__tx|__ty|__tz|__t_start|__t_end|__claim_chunk)\s*(?:(?<![=!<>])=(?!=)|\+=|-=|\*=|/=|\+\+|--)", stripped_pe):
                        coords_unpack_ok = False
                        issues.append(f"Parallel-entry region {reg['region_idx']} mutates tile dispatch variable/chunk bound inside loop body")

                if not has_uniform_exit or q_arr_name not in blk_inner or q_tail_name not in blk_inner:
                    rq_all_structure_ok = False
                    issues.append(f"Region {reg['region_idx']} missing valid {scheduling_mode} ready-queue loop structure")

                if scheduling_mode == "dynamic_ready":
                    if uses_chunked:
                        unique_claim_ok = (
                            "atomicAdd(&__bean_grp_cursor[__g], (unsigned int)__claim_chunk)" in norm_lb
                            and "if ((int)__t < __rg_ntiles[__g])" in norm_lb
                            and "int __te = (int)__t + __claim_chunk;" in norm_lb
                            and "if (__te > __rg_ntiles[__g]) __te = __rg_ntiles[__g];" in norm_lb
                            and "__cg = __g;" in norm_lb
                            and "__ct = (int)__t;" in norm_lb
                            and "__ce = __te;" in norm_lb
                            and "__smem_claimed_grp = __cg;" in norm_lb
                            and "__smem_claimed_tile = __ct;" in norm_lb
                            and "__smem_claimed_end = __ce;" in norm_lb
                            and "bean_mega_ld_acquire_u32(&__bean_ready_q[" in norm_lb
                        )
                    else:
                        unique_claim_ok = (
                            "atomicAdd(&__bean_grp_cursor[__g], 1u)" in norm_lb
                            and "if ((int)__t < __rg_ntiles[__g])" in norm_lb
                            and "__cg = __g;" in norm_lb
                            and "__ct = (int)__t;" in norm_lb
                            and "bean_mega_ld_acquire_u32(&__bean_ready_q[" in norm_lb
                        )
                    # Reject constant/hardcoded tile, end, or group claim mutations!
                    if re.search(r"__smem_claimed_(?:grp|tile|end)\s*=\s*-?\d+\s*;", norm_lb):
                        unique_claim_ok = False
                        issues.append(f"Region {reg['region_idx']} dynamic_ready overwrites claimed grp/tile/end with constant")
                    if not unique_claim_ok:
                        issues.append(f"Region {reg['region_idx']} dynamic_ready missing valid atomic cursor / chunk clamp / acquire ready_q claim")
                else:
                    m_lanes = re.search(r"const\s+int\s+__ws_lanes\s*=\s*(\d+)\s*;", blk_inner)
                    lanes_v = int(m_lanes.group(1)) if m_lanes else 0
                    rq_ws_lanes = max(rq_ws_lanes, lanes_v)
                    if uses_chunked:
                        distinct_ws = (
                            lanes_v >= 1
                            and "__bean_ws_deques" in blk_inner
                            and "atomicAdd(&__bean_ws_overflow_cursor[__g], (unsigned int)__claim_chunk)" in norm_lb
                            and "int __te = (int)__t + __claim_chunk; if (__te > __nt) __te = __nt;" in norm_lb
                            and "bean_mega_ws_pop_local(__bean_ws_deques, __g * __ws_lanes + __my_lane, __lo, __hi - __lo, __claim_chunk, __te)" in norm_lb
                            and "bean_mega_ws_steal_victim(__bean_ws_deques, __g * __ws_lanes + __victim, __vhi, __vhi - __vlo, __claim_chunk, __te)" in norm_lb
                            and "(__my_lane + __voff) % __ws_lanes" in norm_lb
                            and "__smem_claimed_grp = __cg;" in norm_lb
                            and "__smem_claimed_tile = __ct;" in norm_lb
                            and "__smem_claimed_end = __ce;" in norm_lb
                            and "bean_mega_ld_acquire_u32(&__bean_ws_ready_q[" in norm_lb
                        )
                    else:
                        distinct_ws = (
                            lanes_v >= 1
                            and "__bean_ws_deques" in blk_inner
                            and "bean_mega_ws_pop_local(__bean_ws_deques" in norm_lb
                            and "bean_mega_ws_steal_victim(__bean_ws_deques" in norm_lb
                            and "(__my_lane + __voff) % __ws_lanes" in norm_lb
                            and "bean_mega_ld_acquire_u32(&__bean_ws_ready_q[" in norm_lb
                        )
                    if re.search(r"__smem_claimed_(?:grp|tile|end)\s*=\s*-?\d+\s*;", norm_lb):
                        distinct_ws = False
                        issues.append(f"Region {reg['region_idx']} work_steal overwrites claimed grp/tile/end with constant")
                    if not distinct_ws:
                        rq_all_ws_distinct_ok = False
                        issues.append(f"Region {reg['region_idx']} work_steal missing distinct chunked local-deque pop + victim-steal loop")
                    unique_claim_ok = distinct_ws and has_ws_helpers

                # Verify __rg_init_ready matches exact zero-indegree groups & __rg_ntiles matches gx*gy*gz!
                init_ready_p = _parse_int_array_init(blk_inner, "__rg_init_ready")
                expected_init_ready = [gi for gi in range(exp_G) if init_indegs_p[gi] == 0]
                if init_ready_p != expected_init_ready:
                    rq_all_structure_ok = False
                    issues.append(
                        f"Region {reg['region_idx']} __rg_init_ready={init_ready_p} != expected {expected_init_ready}"
                    )
                if not is_pe_reg:
                    ntiles_arr_p = _parse_expr_array_init(blk_inner, "__rg_ntiles")
                    if ntiles_arr_p is None or len(ntiles_arr_p) != exp_G:
                        rq_all_structure_ok = False
                        issues.append(f"Region {reg['region_idx']} missing valid __rg_ntiles array")
                    else:
                        for gi_nt in range(exp_G):
                            if _norm_ws(ntiles_arr_p[gi_nt]) not in (
                                f"__rg_gx[{gi_nt}] * __rg_gy[{gi_nt}] * __rg_gz[{gi_nt}]",
                                f"(__rg_gx[{gi_nt}] * __rg_gy[{gi_nt}] * __rg_gz[{gi_nt}])",
                            ):
                                rq_all_structure_ok = False
                                issues.append(f"Region {reg['region_idx']} __rg_ntiles[{gi_nt}] mutated: {ntiles_arr_p[gi_nt]!r}")

                # Locate BOTH `switch (__claimed_grp)` blocks inside `loop_body`:
                #   Switch #1: tile execution per fusion group (enclosed by chunk `for` loop when chunked!)
                #   Switch #2: successor `__bean_grp_done_deps` publication upon group completion
                sw_matches = list(re.finditer(r"switch\s*\(\s*__claimed_grp\s*\)", loop_body))
                if len(sw_matches) < 2:
                    rq_all_structure_ok = False
                    issues.append(f"Region {reg['region_idx']} missing tile-exec or dep-publish switch(__claimed_grp)")
                    continue
                sw1_blk = _extract_brace_body(loop_body, sw_matches[0].end())
                sw2_blk = _extract_brace_body(loop_body, sw_matches[1].end())
                if sw1_blk is None or sw2_blk is None:
                    rq_all_structure_ok = False
                    issues.append(f"Region {reg['region_idx']} unbalanced switch(__claimed_grp) braces")
                    continue

                # Addition 4: Verify exact chunk execution loop `for (int __tlin[_g] = __t_start; __tlin[_g] < __t_end; ++__tlin[_g])`
                chunk_loop_ok = True
                if uses_chunked:
                    tvar = "__tlin_g" if is_pe_reg else "__tlin"
                    chk_for_m = re.search(
                        rf"for\s*\(\s*int\s+{tvar}\s*=\s*__t_start\s*;\s*{tvar}\s*<\s*__t_end\s*;\s*\+\+\s*{tvar}\s*\)",
                        loop_body[: sw_matches[0].start()],
                    )
                    if chk_for_m is None or _has_spurious_control_guard_before(loop_body, chk_for_m.start()):
                        chunk_loop_ok = False
                        unique_claim_ok = False
                        issues.append(
                            f"Region {reg['region_idx']} missing exact chunk loop "
                            f"`for (int {tvar} = __t_start; {tvar} < __t_end; ++{tvar})`"
                        )
                    else:
                        chk_for_blk = _extract_brace_body(loop_body, chk_for_m.end())
                        chk_open = loop_body.find("{", chk_for_m.end())
                        if chk_for_blk is None or not (chk_open < sw_matches[0].start() < chk_open + len(chk_for_blk)):
                            chunk_loop_ok = False
                            unique_claim_ok = False
                            issues.append(f"Region {reg['region_idx']} switch(__claimed_grp) not enclosed in chunk loop")

                # Check release `__threadfence();` BEFORE `atomicAdd(&__bean_grp_done_tiles[__claimed_grp], ...)`
                sw1_end_pos = loop_body.find("{", sw_matches[0].end()) + len(sw1_blk)
                between_sw = loop_body[sw1_end_pos : sw_matches[1].start()]
                norm_bsw = _norm_ws(between_sw)
                m_tf = re.search(r"__threadfence\s*\(\s*\)\s*;", between_sw)
                if uses_chunked:
                    m_dt = re.search(
                        r"atomicAdd\s*\(\s*&__bean_grp_done_tiles\s*\[\s*__claimed_grp\s*\]\s*,\s*__chunk_done\s*\)\s*\+\s*__chunk_done",
                        between_sw,
                    )
                    has_chunk_done_def = (
                        "if (threadIdx.x == 0 && __t_end > __t_start)" in norm_bsw
                        and "const unsigned int __chunk_done = (unsigned int)(__t_end - __t_start);" in norm_bsw
                    )
                    has_release_fence_region = bool(
                        has_chunk_done_def
                        and m_dt is not None
                        and m_tf is not None
                        and m_tf.start() < m_dt.start()
                        and "if ((int)__done_t == __rg_ntiles[__claimed_grp])" in norm_bsw
                    )
                    if not has_release_fence_region:
                        issues.append(
                            f"Region {reg['region_idx']} missing valid chunked completion commit "
                            f"(__t_end > __t_start, __threadfence(), __chunk_done = __t_end - __t_start, atomicAdd)"
                        )
                else:
                    m_dt = re.search(r"atomicAdd\s*\(\s*&__bean_grp_done_tiles\s*\[\s*__claimed_grp\s*\]\s*,\s*1u\s*\)", between_sw)
                    has_release_fence_region = bool(
                        m_dt is not None
                        and m_tf is not None
                        and m_tf.start() < m_dt.start()
                        and "if ((int)__done_t == __rg_ntiles[__claimed_grp])" in norm_bsw
                    )
                    if not has_release_fence_region:
                        issues.append(f"Region {reg['region_idx']} missing __threadfence() before atomicAdd(__bean_grp_done_tiles)")

                # Verify `atomicAdd(__bean_total_groups_done, 1u)` after switch #2
                sw2_end_pos = loop_body.find("{", sw_matches[1].end()) + len(sw2_blk)
                after_sw2 = loop_body[sw2_end_pos:]
                if "atomicAdd(__bean_total_groups_done, 1u)" not in _norm_ws(after_sw2) or "__threadfence();" not in after_sw2:
                    rq_all_structure_ok = False
                    issues.append(f"Region {reg['region_idx']} missing __threadfence() + atomicAdd(__bean_total_groups_done, 1u)")

                # Parse Switch #2 (successor publications per local group `gi`)
                sw2_in = sw2_blk[1:-1]
                published_succs_by_local: Dict[int, List[int]] = {gi: [] for gi in range(exp_G)}
                for cm2 in re.finditer(r"case\s+(\d+)\s*:", sw2_in):
                    gi_c = int(cm2.group(1))
                    cblk2 = _extract_brace_body(sw2_in, cm2.end())
                    if cblk2 is None or gi_c >= exp_G:
                        continue
                    c2_in = cblk2[1:-1]
                    for dm in re.finditer(
                        r"if\s*\(\s*atomicAdd\s*\(\s*&__bean_grp_done_deps\s*\[\s*(\d+)\s*\]\s*,\s*1u\s*\)\s*\+\s*1u\s*==\s*\(\s*unsigned\s+int\s*\)\s*__rg_init_indeg\s*\[\s*(\d+)\s*\]\s*\)",
                        c2_in,
                    ):
                        s1, s2 = int(dm.group(1)), int(dm.group(2))
                        if s1 != s2 or _has_spurious_control_guard_before(c2_in, dm.start()):
                            continue
                        pub_blk = _extract_brace_body(c2_in, dm.end())
                        if pub_blk is None:
                            continue
                        pn = _norm_ws(pub_blk)
                        if (
                            f"atomicAdd({q_tail_name}, 1u)" in pn
                            and "__threadfence();" in pn
                            and f"bean_mega_st_release_u32(&{q_arr_name}[__qslot], (unsigned int)({s1} + 1))" in pn
                        ):
                            published_succs_by_local[gi_c].append(s1)

                # Build parsed ReadyQueueGroup records for this region
                ggids = reg["global_group_ids"]
                for gi in range(exp_G):
                    g_glob = ggids[gi]
                    preds_glob = [ggids[p] for p in reg["g_preds"][gi]]
                    succs_glob = [ggids[s] for s in reg["g_succs"][gi]]
                    pub_local = sorted(set(published_succs_by_local[gi]))
                    rq_groups_parsed.append({
                        "group_id": g_glob,
                        "region_idx": int(reg["region_idx"]),
                        "init_in_degree": len(preds_glob),
                        "pred_groups": preds_glob,
                        "succ_groups": succs_glob,
                        "emitted_in_degree": int(init_indegs_p[gi]),
                        "emitted_succ_count": len(pub_local),
                        "emitted_has_fence": has_release_fence_region,
                        "emitted_unique_claim": unique_claim_ok and chunk_loop_ok,
                    })

                # Parse Switch #1 (tile invocations per local group `gi`)
                sw1_in = sw1_blk[1:-1]
                for cm1 in re.finditer(r"case\s+(\d+)\s*:", sw1_in):
                    gi_c = int(cm1.group(1))
                    cblk1 = _extract_brace_body(sw1_in, cm1.end())
                    if cblk1 is None or gi_c >= exp_G:
                        continue
                    c1_in = cblk1[1:-1]
                    g_glob = ggids[gi_c]
                    pub_glob = [ggids[s] for s in sorted(set(published_succs_by_local[gi_c])) if s < exp_G]
                    if is_pe_reg:
                        assert pt_reg is not None
                        pv = pt_reg.param_var
                        np_s = str(pt_reg.num_params_dim)
                        len_d = pt_reg.length_dim_name
                        norm_c1 = _norm_ws(c1_in)
                        m_egx = re.search(r"const\s+int\s+__egx\s*=\s*([^;]+);", c1_in)
                        m_egy = re.search(r"const\s+int\s+__egy\s*=\s*([^;]+);", c1_in)
                        m_egz = re.search(r"const\s+int\s+__egz\s*=\s*([^;]+);", c1_in)
                        pe_map_ok = (
                            m_egx is not None and m_egy is not None and m_egz is not None
                            and f"if (__tlin_g < __pe_cur_base_{gi_c}) {{ __pe_cur_p_{gi_c} = 0; __pe_cur_base_{gi_c} = 0; }}" in norm_c1
                            and f"for (; __pe_cur_p_{gi_c} < {np_s}; ++__pe_cur_p_{gi_c})" in norm_c1
                            and f"const int {len_d} = {pt_reg.lengths_buffer}[__pe_cur_p_{gi_c}];" in norm_c1
                            and f"if ({len_d} <= 0) continue;" in norm_c1
                            and f"__tlin = __tlin_g - __pe_cur_base_{gi_c};" in norm_c1
                            and f"__pe_cur_base_{gi_c} += __ent;" in norm_c1
                            and f"const int {len_d} = {pt_reg.lengths_buffer}[{pv}];" in norm_c1
                        )
                        if not pe_map_ok:
                            issues.append(f"Parallel-entry region {reg['region_idx']} case {gi_c} missing exact (p_idx, tile) reverse mapping")
                        gx_c_s = _norm_ws(m_egx.group(1)) if m_egx else ""
                        gy_c_s = _norm_ws(m_egy.group(1)) if m_egy else ""
                        gz_c_s = _norm_ws(m_egz.group(1)) if m_egz else ""
                        # Locate tile node blocks AFTER the reverse-mapping `for` loop
                        map_for_m = re.search(rf"for\s*\(\s*;\s*__pe_cur_p_{gi_c}\s*<", c1_in)
                        map_blk = _extract_brace_body(c1_in, map_for_m.end()) if map_for_m else None
                        if map_for_m and map_blk:
                            after_map_start = c1_in.find("{", map_for_m.end()) + len(map_blk)
                            c1_nodes_src = c1_in[after_map_start:]
                        else:
                            c1_nodes_src = c1_in
                        for ibs, _ibe, iblk in _extract_top_level_brace_blocks(c1_nodes_src):
                            ib_guarded = dispatch_guarded or _has_spurious_control_guard_before(c1_nodes_src, ibs)
                            _parse_inner_node_block(
                                iblk[1:-1],
                                parent_guarded=ib_guarded,
                                in_lp_flag=in_lp,
                                cur_lp_obj=cur_lp,
                                gx_s=gx_c_s,
                                gy_s=gy_c_s,
                                gz_s=gz_c_s,
                                tile_loop_ok=(not dispatch_guarded) and has_uniform_exit and unique_claim_ok and chunk_loop_ok and pe_map_ok,
                                coords_unpack_ok=coords_unpack_ok,
                                emitted_waits=emitted_xregion_waits,
                                fusion_gid_parsed=g_glob,
                                rq_publish_gids=pub_glob,
                                rq_has_fence=has_release_fence_region,
                            )
                    else:
                        assert gx_arr_p is not None and gy_arr_p is not None and gz_arr_p is not None
                        for ibs, _ibe, iblk in _extract_top_level_brace_blocks(c1_in):
                            ib_guarded = dispatch_guarded or _has_spurious_control_guard_before(c1_in, ibs)
                            _parse_inner_node_block(
                                iblk[1:-1],
                                parent_guarded=ib_guarded,
                                in_lp_flag=in_lp,
                                cur_lp_obj=cur_lp,
                                gx_s=gx_arr_p[gi_c],
                                gy_s=gy_arr_p[gi_c],
                                gz_s=gz_arr_p[gi_c],
                                tile_loop_ok=(not dispatch_guarded) and has_uniform_exit and unique_claim_ok and chunk_loop_ok,
                                coords_unpack_ok=coords_unpack_ok,
                                emitted_waits=emitted_xregion_waits,
                                fusion_gid_parsed=g_glob,
                                rq_publish_gids=pub_glob,
                                rq_has_fence=has_release_fence_region,
                            )

        if reg_cursor != len(regions):
            rq_all_structure_ok = False
            issues.append(f"Parsed {reg_cursor} {scheduling_mode} regions != expected {len(regions)}")

        total_g = sum(len(r["groups"]) for r in regions)
        parsed_rq_spec = {
            "queue_cap": rq_total_cap if rq_all_caps_ok else 0,
            "num_groups": total_g,
            "is_work_steal": (scheduling_mode == "work_steal"),
            "ws_lanes": rq_ws_lanes,
            "claim_chunk_size": parsed_claim_chunk_size,
            "has_distinct_work_steal_loop": rq_all_ws_distinct_ok,
            "has_ready_queue_structure": rq_all_structure_ok,
            "has_acquire_release_sync": has_acq_rel_u32,
            "groups": rq_groups_parsed,
        }

    if len(parsed_stages) != len(topo):
        missing = sorted(set(topo) - matched_nids)
        issues.append(f"Emitted CUDA missing stages for graph nodes: {missing}")

    for pt_rec in param_table_loops_parsed:
        lid = str(pt_rec["loop_id"])
        pt_rec["fallback_disjoint_and_args_valid"] = bool(fallback_pt_disjoint_ok_by_loop.get(lid, False))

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
        parsed_smem_variants=parsed_smem_variants,
        parsed_smem_bytes=parsed_smem_bytes,
        parsed_ready_queue_spec=parsed_rq_spec,
        parsed_non_const_abi=parsed_non_const_abi,
        param_table_loops_parsed=param_table_loops_parsed,
        parsed_no_restrict_abi=parsed_no_restrict_abi,
        launch_geom_valid=launch_geom_ok,
        no_early_exit=no_early_exit_ok,
        pt_runtime_disjoint_checked=pt_runtime_disj_ok,
        pt_overflow_guarded=pt_overflow_ok,
        has_smem_optin_attr=has_smem_optin_attr,
        smem_optin_covers_static=smem_optin_covers_static,
        parsed_claim_chunk_size=parsed_claim_chunk_size,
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


def _compute_rq_group_ranks(rq_spec: Dict[str, Any]) -> List[int]:
    """Compute topological rank witness over fusion-group DAG for `SymReadyQueueSpec`."""
    n = int(rq_spec.get("num_groups", 0))
    if n <= 0:
        return []
    adj: List[Set[int]] = [set() for _ in range(n)]
    indeg: List[int] = [0] * n
    for g in rq_spec.get("groups", ()):
        u = int(g["group_id"])
        for s in g.get("succ_groups", ()):
            v = int(s)
            if 0 <= u < n and 0 <= v < n and v not in adj[u]:
                adj[u].add(v)
                indeg[v] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    topo: List[int] = []
    while q:
        u = q.pop(0)
        topo.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != n:
        return [0] * n
    ranks = [0] * n
    for r, g in enumerate(topo):
        ranks[g] = r
    return ranks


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
    max_tile_smem_bytes: int = 0,
    ready_queue_spec: Optional[Dict[str, Any]] = None,
    sym_mutable_buffers: Optional[Sequence[Dict[str, Any]]] = None,
    sym_param_table_loops: Optional[Sequence[Dict[str, Any]]] = None,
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
            f"waitMultKind := {wmk}, "
            f"smemHandoff := {_lean_bool(bool(e.get('smem_handoff', False)))}, "
            f"smemSliceOffset := {int(e.get('smem_slice_offset', 0))}, "
            f"smemSliceBytes := {int(e.get('smem_slice_bytes', 0))}, "
            f"smemHandoffSafe := {_lean_bool(bool(e.get('smem_handoff_safe', True)))}, "
            f"smemFusionGroup := {int(e.get('smem_fusion_group', 0))}"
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
        sm_offs_s = ", ".join(str(int(o)) for o in ps.get("emitted_smem_handoff_offs", ()))
        rq_pub_s = ", ".join(str(int(g)) for g in ps.get("emitted_ready_queue_publish", ()))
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
            f"emittedSignals := [{sigs_s}], "
            f"emittedSmemHandoffOffs := [{sm_offs_s}], "
            f"emittedPostTileBarrier := {_lean_bool(bool(ps.get('emitted_post_tile_barrier', True)))}, "
            f"emittedReadyQueuePublish := [{rq_pub_s}], "
            f"emittedReleaseFence := {_lean_bool(bool(ps.get('emitted_release_fence', True)))}, "
            f"fusionGroupId := {int(ps.get('fusion_group_id', 0))}, "
            f"emittedNoEarlyExit := {_lean_bool(bool(ps.get('emitted_no_early_exit', True)))}, "
            f"emittedLaunchGeomValid := {_lean_bool(bool(ps.get('emitted_launch_geom_valid', True)))}, "
            f"emittedTileClaimComplete := {_lean_bool(bool(ps.get('emitted_tile_claim_complete', True)))}, "
            f"emittedSchedulerTransitionValid := {_lean_bool(bool(ps.get('emitted_scheduler_transition_valid', True)))}"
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
        f"ptxasInspected := {_lean_bool(bool(envelope.get('ptxas_inspected', True)))}, "
        f"allDeviceFuncsInspected := {_lean_bool(bool(envelope.get('all_device_funcs_inspected', True)))}, "
        f"exactEntryMatched := {_lean_bool(bool(envelope.get('exact_entry_matched', True)))}, "
        f"totalDeviceSpillBytes := {int(envelope.get('total_device_spill_bytes', envelope.get('actual_spill_bytes', 0)))}"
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

    if ready_queue_spec is None:
        rq_s = "none"
    else:
        rq_ranks = _compute_rq_group_ranks(ready_queue_spec)
        def _fmt_rqg(g: Dict[str, Any]) -> str:
            preds_s = ", ".join(str(int(p)) for p in g.get("pred_groups", ()))
            succs_s = ", ".join(str(int(s)) for s in g.get("succ_groups", ()))
            return (
                "{ "
                f"groupId := {int(g['group_id'])}, "
                f"regionIdx := {int(g.get('region_idx', 0))}, "
                f"initInDegree := {int(g['init_in_degree'])}, "
                f"predGroups := [{preds_s}], "
                f"succGroups := [{succs_s}], "
                f"emittedInDegree := {int(g['emitted_in_degree'])}, "
                f"emittedSuccCount := {int(g['emitted_succ_count'])}, "
                f"emittedHasFence := {_lean_bool(bool(g['emitted_has_fence']))}, "
                f"emittedUniqueClaim := {_lean_bool(bool(g['emitted_unique_claim']))}"
                " }"
            )
        rq_groups_s = "[" + ", ".join(_fmt_rqg(g) for g in ready_queue_spec.get("groups", ())) + "]"
        rq_ranks_s = "[" + ", ".join(str(r) for r in rq_ranks) + "]"
        rq_s = (
            "some { "
            f"queueCap := {int(ready_queue_spec['queue_cap'])}, "
            f"numGroups := {int(ready_queue_spec['num_groups'])}, "
            f"isWorkSteal := {_lean_bool(bool(ready_queue_spec['is_work_steal']))}, "
            f"wsLanes := {int(ready_queue_spec.get('ws_lanes', 0))}, "
            f"hasDistinctWorkStealLoop := {_lean_bool(bool(ready_queue_spec.get('has_distinct_work_steal_loop', False)))}, "
            f"hasReadyQueueStructure := {_lean_bool(bool(ready_queue_spec.get('has_ready_queue_structure', False)))}, "
            f"hasAcquireReleaseSync := {_lean_bool(bool(ready_queue_spec.get('has_acquire_release_sync', False)))}, "
            f"groups := {rq_groups_s}, "
            f"groupRanks := {rq_ranks_s}"
            " }"
        )

    def _fmt_mb(mb: Dict[str, Any]) -> str:
        ws = ", ".join(f"({int(u)}, {int(v)})" for u, v in mb.get("writers", ()))
        rs = ", ".join(f"({int(u)}, {int(v)})" for u, v in mb.get("readers", ()))
        return (
            "{ "
            f"physBufId := {int(mb['phys_buf_id'])}, "
            f"isWeightOrInput := {_lean_bool(bool(mb['is_weight_or_input']))}, "
            f"explicitMutable := {_lean_bool(bool(mb['explicit_mutable']))}, "
            f"emittedNonConstAbi := {_lean_bool(bool(mb['emitted_non_const_abi']))}, "
            f"writers := [{ws}], "
            f"readers := [{rs}], "
            f"inPlaceSameTileSafe := {_lean_bool(bool(mb.get('in_place_same_tile_safe', True)))}, "
            f"inPlaceThreadOwnershipSafe := {_lean_bool(bool(mb.get('in_place_thread_ownership_safe', True)))}, "
            f"inPlaceNoAliasedRestrict := {_lean_bool(bool(mb.get('in_place_no_aliased_restrict', True)))}, "
            f"inPlaceSnapshotBarrierValid := {_lean_bool(bool(mb.get('in_place_snapshot_barrier_valid', True)))}"
            " }"
        )

    def _fmt_pt(pt: Dict[str, Any]) -> str:
        bidxs = ", ".join(str(int(x)) for x in pt.get("body_node_indices", ()))
        tids = ", ".join(str(int(x)) for x in pt.get("table_phys_buf_ids", ()))
        return (
            "{ "
            f"loopIdx := {int(pt['loop_idx'])}, "
            f"numParams := {int(pt['num_params'])}, "
            f"bodyNodeIndices := [{bidxs}], "
            f"tablePhysBufIds := [{tids}], "
            f"lengthsPhysBufId := {int(pt['lengths_phys_buf_id'])}, "
            f"entriesPairwiseDisjoint := {_lean_bool(bool(pt.get('entries_pairwise_disjoint', False)))}, "
            f"emittedLoopPresent := {_lean_bool(bool(pt.get('emitted_loop_present', False)))}, "
            f"emittedLengthBoundGuard := {_lean_bool(bool(pt.get('emitted_length_bound_guard', False)))}, "
            f"emittedNullEntryGuard := {_lean_bool(bool(pt.get('emitted_null_entry_guard', False)))}, "
            f"emittedTableIndexingValid := {_lean_bool(bool(pt.get('emitted_table_indexing_valid', False)))}, "
            f"emittedHostValidation := {_lean_bool(bool(pt.get('emitted_host_validation', False)))}, "
            f"emittedGridCeilComplete := {_lean_bool(bool(pt.get('emitted_grid_ceil_complete', True)))}, "
            f"emittedLengthsCapacityChecked := {_lean_bool(bool(pt.get('emitted_lengths_capacity_checked', True)))}, "
            f"emittedRuntimeDisjointChecked := {_lean_bool(bool(pt.get('emitted_runtime_disjoint_checked', True)))}, "
            f"emittedOverflowGuarded := {_lean_bool(bool(pt.get('emitted_overflow_guarded', True)))}, "
            f"emittedNoParamSkipContinue := {_lean_bool(bool(pt.get('emitted_no_param_skip_continue', True)))}, "
            f"emittedGridExprs := [" + ", ".join(_lean_str(x) for x in pt.get("emitted_grid_exprs", ())) + "], "
            f"requiredGridExprs := [" + ", ".join(_lean_str(x) for x in pt.get("required_grid_exprs", ())) + "], "
            f"fallbackDisjointAndArgsValid := {_lean_bool(bool(pt.get('fallback_disjoint_and_args_valid', True)))}"
            " }"
        )

    mb_s = "[" + ", ".join(_fmt_mb(mb) for mb in (sym_mutable_buffers or ())) + "]"
    pt_s = "[" + ", ".join(_fmt_pt(pt) for pt in (sym_param_table_loops or ())) + "]"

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
        f"  layerLoops := {loops_s},",
        f"  maxTileSmemBytes := {int(max_tile_smem_bytes)},",
        f"  readyQueueSpec := {rq_s},",
        f"  mutableBuffers := {mb_s},",
        f"  paramTableLoops := {pt_s}",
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
    auto_expand_split_k: bool = True,
    lean_dir: Optional[Union[str, Path]] = None,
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
    from bean_mega_emit import (
        _build_symbolic_stage_tables,
        _eval_dim_val,
        _lower_unique_ops,
        _partition_graph_regions,
        _plan_tile_local_smem_handoff,
        _resolve_node_grid_exprs,
        _validate_layer_loops_structure,
        _validate_param_table_loops_structure,
    )
    from bean_mega_footprint import prove_tile_local_locality
    from bean_verify_strict import verify_ml_strict

    t0 = time.perf_counter()
    if auto_expand_split_k:
        from bean_mega_splitk import expand_mega_split_k, graph_has_expandable_split_k
        if graph_has_expandable_split_k(graph):
            graph = expand_mega_split_k(graph, dims)
    graph_fp = graph.canonical_fingerprint()
    emitted_sha = _sha256_str(cu_src)
    errors: List[str] = []

    try:
        topo = graph.validate()
        tile_modules, _expected_tile_srcs, tile_contracts, tile_kir_fps = _lower_unique_ops(
            graph, envelope, arch=arch
        )
        resolved_grids = _resolve_node_grid_exprs(graph, tile_modules)
        loop_by_node, _loop_order, _ordered_loops = _validate_layer_loops_structure(graph, topo)
        pt_loop_by_node, _pt_order, ordered_pt_loops = _validate_param_table_loops_structure(
            graph, topo, loop_by_node
        )
        regions, node_to_global_gid = _partition_graph_regions(
            topo, loop_by_node, graph.edges, pt_loop_by_node=pt_loop_by_node
        )
        handoff_info = _plan_tile_local_smem_handoff(
            graph,
            dims,
            topo,
            tile_modules,
            tile_contracts,
            resolved_grids,
            graph.edges,
            regions,
            node_to_global_gid,
            envelope,
            scheduling_mode,
            enable_tile_local_smem_handoff=True,
        )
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

    # 1. Parse ACTUAL emitted CUDA persistent megakernel (including P1-9 SMEM handoff & P1-10 ready-queue/work-steal)
    parsed = parse_emitted_mega_cuda(
        cu_src,
        graph,
        tile_modules,
        resolved_grids,
        scheduling_mode=scheduling_mode,
        expected_block_threads=int(envelope.block_threads),
        expected_node_param_smem=handoff_info["node_param_smem"],
    )
    errors.extend(parsed.issues)

    # Populate P1-9 SMEM handoff edge metadata bound to ACTUAL parsed SMEM offsets in `cu_src`!
    parsed_by_nid = {ps["node_id"]: ps for ps in parsed.parsed_stages}
    edge_plans = handoff_info["edge_plans"]
    for se in sym_edges:
        eid = str(se["edge_id"])
        hp = edge_plans.get(eid)
        p_nid = str(se["prod_node_id"])
        c_nid = str(se["cons_node_id"])
        p_ps = parsed_by_nid.get(p_nid)
        c_ps = parsed_by_nid.get(c_nid)
        p_used_smem = bool(p_ps and p_ps.get("emitted_smem_handoff_offs"))
        c_used_smem = bool(c_ps and c_ps.get("emitted_smem_handoff_offs"))
        if hp and hp.get("smem_handoff", False) and (p_used_smem or c_used_smem):
            planned_off = int(hp["smem_slice_offset"])
            # Bind to ACTUAL parsed offset if present (catches overflowed/mutated `__bean_mega_smem + <off>` in Lean!)
            actual_off = planned_off
            if p_ps and p_ps.get("emitted_smem_handoff_offs"):
                if planned_off not in p_ps["emitted_smem_handoff_offs"]:
                    actual_off = int(p_ps["emitted_smem_handoff_offs"][0])
            se["smem_handoff"] = True
            se["smem_slice_offset"] = actual_off
            se["smem_slice_bytes"] = int(hp["smem_slice_bytes"])
            se["smem_handoff_safe"] = True
            se["smem_fusion_group"] = int(hp["fusion_group_id"])
        elif p_used_smem or c_used_smem:
            # Emitted CUDA attempted SMEM handoff on an ineligible edge -> fail closed in Lean!
            raw_off = int((p_ps or c_ps)["emitted_smem_handoff_offs"][0])
            se["smem_handoff"] = True
            se["smem_slice_offset"] = raw_off
            se["smem_slice_bytes"] = int(hp.get("smem_slice_bytes", 16)) if hp else 16
            se["smem_handoff_safe"] = False
            se["smem_fusion_group"] = int(node_to_global_gid.get(p_nid, 0))
            errors.append(f"Emitted CUDA uses SMEM handoff on ineligible edge {eid!r}")
        else:
            se["smem_handoff"] = False
            se["smem_slice_offset"] = 0
            se["smem_slice_bytes"] = 0
            se["smem_handoff_safe"] = True
            se["smem_fusion_group"] = int(node_to_global_gid.get(p_nid, 0))

    # 2. Extract ACTUAL `<op>_tile` bodies (AND any emitted P1-9 `<op>__smem_<params>_tile` variants!)
    #    from `cu_src` and run `verify_ml_strict` directly on ALL of them!
    unique_ops = graph.unique_op_nodes()
    extracted_tiles: Dict[str, Tuple[Optional[str], Optional[str], List[str]]] = {}
    for op_name in sorted(unique_ops.keys()):
        _, km = tile_modules[op_name]
        recon_cu, body_sha, t_issues = reconstruct_standalone_from_extracted_tile(cu_src, op_name, km)
        extracted_tiles[op_name] = (recon_cu, body_sha, t_issues)
        errors.extend(t_issues)

    extracted_smem_variants: Dict[str, Tuple[str, Optional[str], List[str]]] = {}
    for var_base, (orig_op, smem_ps) in sorted(parsed.parsed_smem_variants.items()):
        if orig_op not in tile_modules:
            errors.append(f"Unknown base op {orig_op!r} for SMEM-handoff tile {var_base}")
            continue
        _, orig_km = tile_modules[orig_op]
        recon_sm, _sha_sm, sm_issues = reconstruct_standalone_from_extracted_tile(
            cu_src, orig_op, orig_km, fn_name_override=var_base, expected_smem_params=smem_ps
        )
        extracted_smem_variants[var_base] = (orig_op, recon_sm, sm_issues)
        errors.extend(sm_issues)

    per_tile_strict: Dict[str, bool] = {}
    if verify_tiles_strict_v1:
        def _run_tile_strict(op_name: str) -> Tuple[str, bool, str]:
            prog, km = tile_modules[op_name]
            recon_cu, _bsha, t_iss = extracted_tiles[op_name]
            if recon_cu is None or t_iss:
                return op_name, False, "; ".join(t_iss) or "Tile extraction failed"
            res = verify_ml_strict(prog, km, recon_cu, kernel_name=op_name, lean_dir=lean_dir)
            return op_name, bool(res.ok), str(res.error or "")

        def _run_smem_variant_strict(var_base: str) -> Tuple[str, bool, str]:
            orig_op, recon_sm, sm_iss = extracted_smem_variants[var_base]
            prog, orig_km = tile_modules[orig_op]
            if recon_sm is None or sm_iss:
                return var_base, False, "; ".join(sm_iss) or "SMEM tile extraction failed"
            res = verify_ml_strict(prog, orig_km, recon_sm, kernel_name=orig_op, lean_dir=lean_dir)
            return var_base, bool(res.ok), str(res.error or "")

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(unique_ops) + len(extracted_smem_variants)))) as pool:
            for op_name, ok, err in pool.map(_run_tile_strict, sorted(unique_ops.keys())):
                per_tile_strict[op_name] = ok
                if not ok:
                    errors.append(f"Tile {op_name} extracted from emitted CUDA failed strict_v1: {err[:240]}")
            for var_base, ok, err in pool.map(_run_smem_variant_strict, sorted(extracted_smem_variants.keys())):
                orig_op = extracted_smem_variants[var_base][0]
                if not ok:
                    per_tile_strict[orig_op] = False
                    errors.append(f"SMEM-handoff tile {var_base} extracted from emitted CUDA failed strict_v1: {err[:240]}")
    else:
        # NEVER fabricate `strictV1Passed = True` when per-tile verification was skipped (P0-3)!
        for op_name in sorted(unique_ops.keys()):
            per_tile_strict[op_name] = False
        if not allow_partial:
            errors.append(
                "Per-tile strict_v1 verification was skipped (verify_tiles_strict_v1=False); "
                "strict end-to-end verification fails closed"
            )

    # 3. Independently inspect post-compile PTXAS resources on ACTUAL `cu_src` across ALL device functions (P0-6)
    kname = f"bean_mega_{graph.name}_kernel"
    ptx_dict: Optional[Dict[str, Any]] = None
    actual_regs = 0
    actual_spill = 0
    total_dev_spill = 0
    all_dev_funcs_ok = False
    exact_entry_ok = False
    max_tile_smem_aligned = int(handoff_info["max_tile_smem_bytes"])
    required_smem = max(max_tile_smem_aligned, int(parsed.parsed_smem_bytes))
    actual_smem = required_smem
    ptxas_inspected = False
    if run_ptxas:
        ptx = inspect_cuda_ptxas_resources(cu_src, kname, arch=arch, timeout_s=timeout_s)
        ptx_dict = ptx.to_dict()
        all_dev_funcs_ok = bool(ptx.all_device_funcs_inspected)
        exact_entry_ok = bool(ptx.exact_entry_matched)
        if not ptx.compiled:
            errors.append(f"nvcc ptxas compilation/inspection failed on emitted CUDA: {ptx.error[:300]}")
            actual_regs = int(envelope.max_regs) + 1  # fail closed in Lean too!
            actual_spill = 1
            total_dev_spill = max(1, int(ptx.total_device_spill_bytes))
            ptxas_inspected = False
        else:
            actual_regs = int(ptx.registers)
            actual_spill = int(ptx.total_spill_bytes)
            total_dev_spill = int(ptx.total_device_spill_bytes)
            actual_smem = max(required_smem, int(ptx.smem_static_bytes))
            ptxas_inspected = True
            if total_dev_spill > 0 and bool(getattr(envelope, "zero_spill", True)):
                errors.append(
                    f"PTXAS detected {total_dev_spill} B total spills/stack-frame across entry+device functions"
                )
            # Surgical Addition 3: Enforce static+dynamic SMEM <= hw_max_smem_optin AND verify
            # `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` whenever > 48 KiB!
            from bean_hw import gpu_info_for_arch
            hw_max_smem_optin = int(gpu_info_for_arch(arch).max_smem_per_block_optin)
            total_block_smem = int(ptx.smem_static_bytes) + int(required_smem)
            if total_block_smem > hw_max_smem_optin:
                errors.append(
                    f"Total CTA SMEM {ptx.smem_static_bytes} B (ptxas static) + {required_smem} B (dynamic) = "
                    f"{total_block_smem} B exceeds hardware opt-in limit {hw_max_smem_optin} B on {arch}"
                )
            if total_block_smem > 48 * 1024:
                if not parsed.has_smem_optin_attr:
                    errors.append(
                        f"Total CTA SMEM {total_block_smem} B ({ptx.smem_static_bytes} B static + "
                        f"{required_smem} B dynamic) > 49152 B, but host launcher is missing "
                        f"cudaFuncSetAttribute({kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, ...)"
                    )
                elif required_smem <= 48 * 1024 and not parsed.smem_optin_covers_static:
                    errors.append(
                        f"Total CTA SMEM {total_block_smem} B ({ptx.smem_static_bytes} B static + "
                        f"{required_smem} B dynamic) > 49152 B while dynamic SMEM <= 49152 B, "
                        f"but host launcher cudaFuncSetAttribute guard ignores static SMEM"
                    )
    else:
        if required_smem > 48 * 1024 and not parsed.has_smem_optin_attr:
            errors.append(
                f"Dynamic SMEM {required_smem} B > 49152 B, but host launcher is missing "
                f"cudaFuncSetAttribute({kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, ...)"
            )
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
        "all_device_funcs_inspected": all_dev_funcs_ok if run_ptxas else True,
        "exact_entry_matched": exact_entry_ok if run_ptxas else True,
        "total_device_spill_bytes": total_dev_spill,
    }

    is_partial_mode = allow_partial and ((not verify_tiles_strict_v1) or (not ptxas_inspected))

    # P2-12 + P0-1 + P0-2 + Addition 2: Build independently audited `sym_mutable_buffers` & `sym_param_table_loops`
    from bean_mega_emit import (
        _buffers_alias_in_memory,
        _required_node_grid_exprs,
        _validate_parallel_entries_safety,
        analyze_inplace_kir_safety,
        canonicalize_param_table_grid_expr,
        check_param_table_grid_completeness,
    )
    req_grids_v = _required_node_grid_exprs(graph, tile_modules)
    clean_cu_v = _strip_cpp_comments(cu_src)

    bmap_v = graph.buffer_map()
    phys_buf_ids_v: Dict[str, int] = {}
    for b in graph.buffers:
        pn = b.alias_of if b.alias_of is not None else b.name
        if pn not in phys_buf_ids_v:
            phys_buf_ids_v[pn] = len(phys_buf_ids_v)
    node_idx_by_id_v = {nid: i for i, nid in enumerate(topo)}

    def _tile_aliased_params_no_restrict(op_nm: str, aliased_pnames: Set[str]) -> bool:
        if not aliased_pnames:
            return True
        m_tf = re.search(rf"__device__\s+(?:__noinline__\s+|__forceinline__\s+)?void\s+{re.escape(op_nm)}_tile\s*\(", clean_cu_v)
        if m_tf is None:
            return False
        par = _extract_balanced_parens(clean_cu_v, m_tf.end() - 1)
        if par is None:
            return False
        for pdecl in _split_top_level_args(par[0]):
            ps = _norm_ws(pdecl)
            m_pn = re.search(r"\b([A-Za-z_]\w*)\s*$", ps)
            if m_pn and m_pn.group(1) in aliased_pnames and "__restrict__" in ps:
                return False
        return True

    sym_mutable_buffers: List[Dict[str, Any]] = []
    for b in graph.buffers:
        if not (b.is_mutable_weight or b.mutable or b.access_mode == "read_write"):
            continue
        pname = b.alias_of if b.alias_of is not None else b.name
        pid = phys_buf_ids_v[pname]
        w_list: List[Tuple[int, int]] = []
        r_list: List[Tuple[int, int]] = []
        in_place_nodes: List[str] = []
        for nid in topo:
            n = nmap[nid]
            nidx = node_idx_by_id_v[nid]
            w_vers = [bind.version for bind in n.output_bindings.values() if bind.buffer == b.name]
            r_vers = [bind.version for bind in n.input_bindings.values() if bind.buffer == b.name]
            for v in w_vers:
                w_list.append((nidx, v))
            for v in r_vers:
                r_list.append((nidx, v))
            if w_vers and r_vers:
                in_place_nodes.append(nid)
        in_place_safe = True
        in_place_thread_safe = True
        in_place_no_restrict = True
        in_place_snap_valid = True
        for nid in in_place_nodes:
            n = nmap[nid]
            _, km_n = tile_modules[n.op_name]
            ge_n = resolved_grids[nid]
            gv_n = (
                max(1, _eval_dim_val(ge_n[0], dims)),
                max(1, _eval_dim_val(ge_n[1], dims)),
                max(1, _eval_dim_val(ge_n[2], dims)),
            )
            loc_res = prove_tile_local_locality(
                km_n, n, km_n, n, b.name, bmap_v, phys_buf_ids_v, dims, gv_n
            )
            if not loc_res.is_safe:
                in_place_safe = False
                errors.append(
                    f"In-place mutable buffer {b.name!r} on node {nid!r} failed tile-local self-containment: "
                    f"{'; '.join(loc_res.reasons)}"
                )
            # P0-1: Per-thread read/write ownership, ordering & intra/inter-warp safety!
            aliased_pairs = [
                (ip, op)
                for ip, ib in n.input_bindings.items()
                for op, ob in n.output_bindings.items()
                if _buffers_alias_in_memory(bmap_v[ib.buffer], bmap_v[ob.buffer], dims)
                and (bmap_v[ib.buffer].alias_of or ib.buffer) == pname
            ]
            st_n = next((s for s in sym_stages if s["node_id"] == nid), None)
            intra_disj = bool(st_n["intra_node_writes_disjoint"]) if st_n is not None else True
            ip_res = analyze_inplace_kir_safety(
                km_n,
                aliased_pairs,
                tile_contained=loc_res.is_safe,
                grid_vals=gv_n,
                intra_node_writes_disjoint=intra_disj,
            )
            if not ip_res["is_safe"]:
                in_place_thread_safe = False
                if not ip_res["snapshot_barrier_valid"]:
                    in_place_snap_valid = False
                errors.append(
                    f"In-place mutable buffer {b.name!r} on node {nid!r} failed per-thread ownership/ordering: "
                    f"{'; '.join(ip_res['reasons'])}"
                )
            # P0-1: Aliased pointers MUST NOT carry `__restrict__` in device tile OR megakernel ABI!
            aliased_pnames = {p for pair in aliased_pairs for p in pair}
            if not _tile_aliased_params_no_restrict(n.op_name, aliased_pnames):
                in_place_no_restrict = False
                errors.append(
                    f"Aliased in-place parameters {sorted(aliased_pnames)} on {n.op_name}_tile illegally retain __restrict__"
                )
            if not parsed.parsed_no_restrict_abi.get(pname, True):
                in_place_no_restrict = False
                errors.append(
                    f"Aliased in-place megakernel ABI parameter {pname!r} illegally retains __restrict__"
                )
        non_const_ok = bool(parsed.parsed_non_const_abi.get(pname, False))
        if w_list and not non_const_ok:
            errors.append(f"Written mutable buffer {b.name!r} has const ABI parameter in emitted CUDA")
        sym_mutable_buffers.append({
            "phys_buf_id": pid,
            "is_weight_or_input": (b.kind in ("weight", "input")),
            "explicit_mutable": (b.is_writable and (b.mutable or b.access_mode == "read_write")),
            "emitted_non_const_abi": non_const_ok,
            "writers": w_list,
            "readers": r_list,
            "in_place_same_tile_safe": in_place_safe,
            "in_place_thread_ownership_safe": in_place_thread_safe,
            "in_place_no_aliased_restrict": in_place_no_restrict,
            "in_place_snapshot_barrier_valid": in_place_snap_valid,
        })

    pt_parsed_map = {str(p["loop_id"]): p for p in parsed.param_table_loops_parsed}
    sym_param_table_loops_v: List[Dict[str, Any]] = []
    for pt_i, pt in enumerate(ordered_pt_loops):
        ordered_body_pt = [nid for nid in topo if nid in set(pt.body_node_ids)]
        pp = pt_parsed_map.get(pt.loop_id, {})
        # Addition 2: Independently verify parallel_entries=True safety (no non-atomic shared writes across p_idx!)
        if pt.parallel_entries:
            try:
                _validate_parallel_entries_safety(graph, pt, tile_modules)
            except Exception as exc:
                errors.append(f"Parallel-entry safety check failed on ParamTableLoop {pt.loop_id!r}: {exc}")
        # P0-2 / Audit Finding 1: Prove symbolic grid equivalence across ALL runtime lengths (NO sample probing!)
        # AND pass exact canonicalized emitted vs derived grid expressions into Lean `MegaSound.lean`!
        pt_grid_ok = True
        pt_emitted_grid_exprs: List[str] = []
        pt_required_grid_exprs: List[str] = []
        for bnid in ordered_body_pt:
            ok_g, g_iss = check_param_table_grid_completeness(
                resolved_grids[bnid], req_grids_v[bnid], pt.length_dim_name, dims
            )
            if not ok_g:
                pt_grid_ok = False
                errors.append(
                    f"ParamTableLoop {pt.loop_id!r} node {bnid!r} failed grid completeness: {'; '.join(g_iss)}"
                )
            for ax in range(3):
                pt_emitted_grid_exprs.append(
                    canonicalize_param_table_grid_expr(resolved_grids[bnid][ax], pt.length_dim_name, dims)
                )
                pt_required_grid_exprs.append(
                    canonicalize_param_table_grid_expr(req_grids_v[bnid][ax], pt.length_dim_name, dims)
                )
        # P0-2 / Audit Finding 3: NEVER treat `pt.require_disjoint_entries` flag as evidence of runtime disjointness!
        rt_disj_checked = bool(pp.get("emitted_runtime_disjoint_checked", False))
        fb_disj_args_ok = bool(pp.get("fallback_disjoint_and_args_valid", False))
        sym_param_table_loops_v.append({
            "loop_idx": pt_i,
            "num_params": max(1, _eval_dim_val(pt.num_params_dim, dims)),
            "body_node_indices": [node_idx_by_id_v[nid] for nid in ordered_body_pt],
            "table_phys_buf_ids": [phys_buf_ids_v[bmap_v[tb].alias_of or tb] for tb in pt.table_buffers],
            "lengths_phys_buf_id": phys_buf_ids_v[bmap_v[pt.lengths_buffer].alias_of or pt.lengths_buffer],
            "entries_pairwise_disjoint": rt_disj_checked and fb_disj_args_ok,
            "emitted_loop_present": bool(pp.get("emitted_loop_present", False)),
            "emitted_length_bound_guard": bool(pp.get("emitted_length_bound_guard", False)),
            "emitted_null_entry_guard": bool(pp.get("emitted_null_entry_guard", False)),
            "emitted_table_indexing_valid": bool(pp.get("emitted_table_indexing_valid", False)),
            "emitted_host_validation": bool(pp.get("emitted_host_validation", False)),
            "emitted_grid_ceil_complete": pt_grid_ok,
            "emitted_lengths_capacity_checked": bool(pp.get("emitted_lengths_capacity_checked", False)),
            "emitted_runtime_disjoint_checked": rt_disj_checked,
            "emitted_overflow_guarded": bool(pp.get("emitted_overflow_guarded", False)),
            "emitted_no_param_skip_continue": bool(pp.get("emitted_no_param_skip_continue", False)),
            "emitted_grid_exprs": pt_emitted_grid_exprs,
            "required_grid_exprs": pt_required_grid_exprs,
            "fallback_disjoint_and_args_valid": fb_disj_args_ok,
        })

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
        max_tile_smem_bytes=max_tile_smem_aligned,
        ready_queue_spec=parsed.parsed_ready_queue_spec,
        sym_mutable_buffers=sym_mutable_buffers,
        sym_param_table_loops=sym_param_table_loops_v,
    )
    lean_res = verify_mega_lean_cert(
        lean_src,
        graph_fingerprint=graph_fp,
        emitted_sha256=emitted_sha,
        timeout_s=timeout_s,
        lean_dir=lean_dir,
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


# ============================================================================
# P3-10: Hybrid MegaExternNode & Unified-Arena Strict Verifier
# ============================================================================


@dataclass
class MegaHybridVerifyResult:
    """Authoritative fail-closed verification result for hybrid Bean + Extern CUDA-Graph plans."""

    passed: bool
    cert_tier: str
    extern_nodes_assumed_abi: Tuple[str, ...]
    segment_results: Dict[str, Any]
    arena_aliasing_free: bool
    alignment_256b_ok: bool
    acyclicity_ok: bool
    reference_equiv_checked: bool
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "cert_tier": self.cert_tier,
            "extern_nodes_assumed_abi": list(self.extern_nodes_assumed_abi),
            "segment_results": dict(self.segment_results),
            "arena_aliasing_free": self.arena_aliasing_free,
            "alignment_256b_ok": self.alignment_256b_ok,
            "acyclicity_ok": self.acyclicity_ok,
            "reference_equiv_checked": self.reference_equiv_checked,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _hybrid_intervals_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def _execute_plan_order_reference_cpu(
    graph: MegaGraph,
    plan: Any,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
) -> Dict[str, Any]:
    """Execute `graph` strictly in `plan.segments` order on CPU (proving hoisting/partitioning equivalence)."""
    from bean_interp import interpret_bean
    from bean_mega_emit import (
        _eval_dim_val,
        _flatten_buffer_values,
        _load_node_program,
        _resolve_extern_fallback_tp,
    )
    from bean_typecheck import typecheck_program

    nmap = graph.node_map()
    bmap = graph.buffer_map()
    env_bufs: Dict[str, Any] = {}
    layer_array_inputs: Dict[str, List[List[Any]]] = {}
    for bname, val in inputs.items():
        if bname in bmap and bmap[bname].is_layer_array:
            layer_array_inputs[bname] = [_flatten_buffer_values(lv) for lv in val]
        else:
            env_bufs[bname] = _flatten_buffer_values(val)

    def _exec_plan_node(nid: str, layer_idx: Optional[int]) -> None:
        node = nmap[nid]
        if isinstance(node, MegaNode):
            prog = _load_node_program(node)
            tp = typecheck_program(prog)
            node_dims = {k: int(v) for k, v in dims.items()}
            for k_d, v_d in node.dim_bindings.items():
                node_dims[k_d] = _eval_dim_val(v_d, dims)
            node_in: Dict[str, Any] = {}
            for pname, bind in node.input_bindings.items():
                if bind.buffer in layer_array_inputs and layer_idx is not None:
                    node_in[pname] = list(layer_array_inputs[bind.buffer][layer_idx])
                else:
                    node_in[pname] = list(env_bufs[bind.buffer])
            for sname, sval in node.scalar_bindings.items():
                node_in[sname] = _eval_dim_val(sval, dims) if isinstance(sval, (int, str)) else sval
            outs = interpret_bean(tp, node_in, node_dims)
            for pname, bind in node.output_bindings.items():
                if bind.buffer in layer_array_inputs and layer_idx is not None:
                    layer_array_inputs[bind.buffer][layer_idx] = list(outs[pname])
                else:
                    env_bufs[bind.buffer] = list(outs[pname])
        else:
            assert isinstance(node, MegaExternNode)
            tp, _ = _resolve_extern_fallback_tp(node)
            prog = tp.program
            node_dims = {k: int(v) for k, v in dims.items()}
            for k_c, v_c in node.c_symbol_or_desc.items():
                if isinstance(v_c, int) and not isinstance(v_c, bool):
                    node_dims.setdefault(k_c, int(v_c))
                elif isinstance(v_c, str) and v_c in dims:
                    node_dims.setdefault(k_c, int(dims[v_c]))
            for k_d, v_d in node.dim_bindings.items():
                node_dims[k_d] = _eval_dim_val(v_d, dims)
            if node.input_bindings:
                node_in = {
                    pname: (
                        list(layer_array_inputs[bind.buffer][layer_idx])
                        if (bind.buffer in layer_array_inputs and layer_idx is not None)
                        else list(env_bufs[bind.buffer])
                    )
                    for pname, bind in node.input_bindings.items()
                }
            else:
                node_in = {
                    p.name: (
                        list(layer_array_inputs[bname][layer_idx])
                        if (bname in layer_array_inputs and layer_idx is not None)
                        else list(env_bufs[bname])
                    )
                    for p, bname in zip(prog.inputs, node.inputs)
                }
            outs = interpret_bean(tp, node_in, node_dims)
            if node.output_bindings:
                for pname, bind in node.output_bindings.items():
                    env_bufs[bind.buffer] = list(outs[pname])
            else:
                for p, bname in zip(prog.outputs, node.outputs):
                    env_bufs[bname] = list(outs[p.name])

    loop_by_nid: Dict[str, MegaLayerLoop] = {}
    for lp in graph.layer_loops:
        for bnid in lp.body_node_ids:
            loop_by_nid[bnid] = lp

    plan_nids: List[str] = [nid for seg in plan.segments for nid in seg.node_ids]
    executed_loops: Set[str] = set()
    for nid in plan_nids:
        if nid in loop_by_nid:
            lp = loop_by_nid[nid]
            if lp.loop_id in executed_loops:
                continue
            executed_loops.add(lp.loop_id)
            n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
            body_set = set(lp.body_node_ids)
            ordered_body = [x for x in plan_nids if x in body_set]
            for layer_i in range(n_layers):
                for bnid in ordered_body:
                    _exec_plan_node(bnid, layer_i)
        else:
            _exec_plan_node(nid, None)
    return env_bufs


def verify_mega_hybrid_strict(
    graph: MegaGraph,
    hybrid_emit: Any,
    dims: Dict[str, int],
    envelope: Optional[Any] = None,
    *,
    verify_tiles_strict_v1: bool = True,
    run_ptxas: bool = False,
    sample_inputs: Optional[Dict[str, Any]] = None,
) -> MegaHybridVerifyResult:
    """Authoritative, fail-closed verifier for hybrid Bean + `MegaExternNode` CUDA-Graph plans (P3-10).

    Explicitly enforces formal trust boundaries:
      - NEVER claims `target_validator_v1` when any `MegaExternNode` is present; records
        `cert_tier = "extern_assumed_abi"` and `extern_nodes_assumed_abi = tuple(...)`.
      - Independently verifies DAG acyclicity & segment convexity against `graph`.
      - Independently recomputes cross-segment buffer liveness & sizes and verifies ZERO
        cross-segment arena aliasing (including extern workspaces!) + strict 256B alignment.
      - Runs per-segment `strict_v1` tile verification on every Bean `MegaNode` across all
        Bean segments when `verify_tiles_strict_v1=True`.
      - Verifies differential CPU equivalence against `reference_all_bean` when `sample_inputs`
        is supplied and all extern nodes provide `fallback_bean_spec`.
    """
    from concurrent.futures import ThreadPoolExecutor
    import math
    from bean_mega_emit import (
        _lower_unique_ops,
        build_reference_all_bean_graph,
        build_segment_subgraph,
        execute_mega_hybrid_reference_cpu,
    )
    from bean_mega_plan import (
        HYBRID_ARENA_ALIGNMENT_BYTES,
        _is_hybrid_arena_buffer,
        _node_read_write_buffers,
        build_hybrid_dependency_dag,
    )
    from bean_sched import MegaEnvelope
    from bean_verify_strict import verify_ml_strict

    errors: List[str] = []
    warnings: List[str] = []
    segment_results: Dict[str, Any] = {}
    extern_nodes = graph.all_extern_nodes()
    extern_assumed = tuple(e.name for e in extern_nodes)
    plan = hybrid_emit.plan
    eff_env = envelope if envelope is not None else MegaEnvelope.for_arch("sm_86")
    arch = str(getattr(eff_env, "arch", "sm_86") or "sm_86")

    # 1. Independently verify DAG acyclicity, completeness, and convex segment ordering
    acyclicity_ok = True
    try:
        graph.validate()
        _topo, adj, _preds, _decl = build_hybrid_dependency_dag(graph)
    except Exception as exc:
        acyclicity_ok = False
        errors.append(f"Hybrid DAG validation/acyclicity failed: {exc}")
        adj = {}

    nmap = graph.node_map()
    bmap = graph.buffer_map()
    expected_node_ids = {n.node_id for n in graph.all_nodes()}
    node_loc: Dict[str, Tuple[int, int]] = {}
    seen_seg_ids: Set[str] = set()

    for seg_i, seg in enumerate(plan.segments):
        if seg.segment_id in seen_seg_ids:
            acyclicity_ok = False
            errors.append(f"Duplicate segment_id {seg.segment_id!r} in hybrid plan")
        seen_seg_ids.add(seg.segment_id)
        if not seg.node_ids:
            acyclicity_ok = False
            errors.append(f"Empty segment {seg.segment_id!r} in hybrid plan")
        if seg.kind == "extern":
            if len(seg.node_ids) != 1 or seg.node_ids[0] not in nmap or not isinstance(nmap[seg.node_ids[0]], MegaExternNode):
                acyclicity_ok = False
                errors.append(f"Extern segment {seg.segment_id!r} must reference exactly one MegaExternNode")
        elif seg.kind == "bean_segment":
            for nid in seg.node_ids:
                if nid not in nmap or not isinstance(nmap[nid], MegaNode):
                    acyclicity_ok = False
                    errors.append(f"Bean segment {seg.segment_id!r} contains non-Bean node {nid!r}")
        else:
            acyclicity_ok = False
            errors.append(f"Unknown segment kind {seg.kind!r} on {seg.segment_id!r}")

        for pos_i, nid in enumerate(seg.node_ids):
            if nid in node_loc:
                acyclicity_ok = False
                errors.append(f"Node {nid!r} appears in multiple hybrid segments")
            node_loc[nid] = (seg_i, pos_i)

    missing_nodes = sorted(expected_node_ids - set(node_loc.keys()))
    extra_nodes = sorted(set(node_loc.keys()) - expected_node_ids)
    if missing_nodes:
        acyclicity_ok = False
        errors.append(f"Hybrid plan missing node(s): {missing_nodes}")
    if extra_nodes:
        acyclicity_ok = False
        errors.append(f"Hybrid plan contains unknown node(s): {extra_nodes}")

    if acyclicity_ok:
        for u, succs in adj.items():
            su, pu = node_loc[u]
            for v in succs:
                sv, pv = node_loc[v]
                if su > sv:
                    acyclicity_ok = False
                    errors.append(
                        f"Topological order violation across segments: edge {u!r} (seg {su}) -> {v!r} (seg {sv})"
                    )
                elif su == sv and pu >= pv:
                    acyclicity_ok = False
                    errors.append(
                        f"Intra-segment topological order violation in seg {su}: edge {u!r} (pos {pu}) -> {v!r} (pos {pv})"
                    )

    # 2. Independently verify 256B alignment and ZERO cross-segment arena aliasing
    alignment_256b_ok = True
    arena_aliasing_free = True
    req_align = HYBRID_ARENA_ALIGNMENT_BYTES

    if int(plan.alignment_bytes) < req_align or (int(plan.alignment_bytes) % req_align) != 0:
        alignment_256b_ok = False
        errors.append(f"Hybrid plan alignment_bytes={plan.alignment_bytes} is not a multiple of {req_align}")
    if int(plan.total_arena_bytes) < 0 or (int(plan.total_arena_bytes) % req_align) != 0:
        alignment_256b_ok = False
        errors.append(f"Hybrid plan total_arena_bytes={plan.total_arena_bytes} is not 256-byte aligned")

    # Independently recompute true cross-segment liveness intervals directly from graph + plan.segments
    indep_first: Dict[str, int] = {}
    indep_last: Dict[str, int] = {}

    def _indep_touch(bn: str, st: int) -> None:
        if bn not in indep_first or st < indep_first[bn]:
            indep_first[bn] = st
        if bn not in indep_last or st > indep_last[bn]:
            indep_last[bn] = st

    for seg_i, seg in enumerate(plan.segments):
        for nid in seg.node_ids:
            if nid not in nmap:
                continue
            rs, ws, _, _ = _node_read_write_buffers(nmap[nid])
            for bn in rs:
                _indep_touch(bn, seg_i)
            for bn in ws:
                _indep_touch(bn, seg_i)

    # Extend independently for MegaLayerLoops
    for lp in graph.layer_loops:
        lp_steps = [node_loc[nid][0] for nid in lp.body_node_ids if nid in node_loc]
        if not lp_steps:
            continue
        lo_lp, hi_lp = min(lp_steps), max(lp_steps)
        for cname in (lp.carried_in_buffer, lp.carried_out_buffer):
            if cname is not None:
                _indep_touch(cname, lo_lp)
                _indep_touch(cname, hi_lp)
        for sname in lp.layer_state_buffers:
            _indep_touch(sname, lo_lp)
            _indep_touch(sname, hi_lp)

    # Verify every arena-eligible used buffer is accounted for in plan.buffer_offsets
    max_step = max(0, len(plan.segments) - 1)
    for b in graph.buffers:
        if _is_hybrid_arena_buffer(b) and b.name in indep_first:
            if b.name not in plan.buffer_offsets:
                arena_aliasing_free = False
                errors.append(f"Arena-eligible intermediate buffer {b.name!r} missing from plan.buffer_offsets")

    # Collect ALL arena allocations (buffers + extern workspaces) with independent sizes & intervals
    # Tuple: (kind, name, off, end, (lo_step, hi_step))
    arena_slices: List[Tuple[str, str, int, int, Tuple[int, int]]] = []
    for bname, off in sorted(plan.buffer_offsets.items()):
        off_i = int(off)
        if off_i < 0 or (off_i % req_align) != 0:
            alignment_256b_ok = False
            errors.append(f"Buffer {bname!r} offset {off_i} is not 256-byte aligned")
        if bname in bmap:
            actual_sz = max(1, bmap[bname].num_bytes_concrete(dims))
        else:
            actual_sz = max(1, int(plan.buffer_sizes.get(bname, 1)))
            errors.append(f"plan.buffer_offsets references unknown buffer {bname!r}")
        plan_sz = int(plan.buffer_sizes.get(bname, actual_sz))
        if plan_sz < actual_sz:
            arena_aliasing_free = False
            errors.append(
                f"Buffer {bname!r} planned size {plan_sz} B < concrete size {actual_sz} B"
            )
        eff_sz = max(actual_sz, plan_sz)
        if off_i + eff_sz > int(plan.total_arena_bytes):
            arena_aliasing_free = False
            errors.append(
                f"Buffer {bname!r} slice [{off_i}, {off_i + eff_sz}) exceeds total_arena_bytes={plan.total_arena_bytes}"
            )
        indep_lt = (indep_first[bname], indep_last[bname]) if bname in indep_first else (0, max_step)
        plan_lt = plan.buffer_liveness.get(bname, indep_lt)
        # Union of independent liveness and declared liveness (fail closed if plan narrowed true liveness!)
        eff_lt = (min(indep_lt[0], plan_lt[0]), max(indep_lt[1], plan_lt[1]))
        arena_slices.append(("buffer", bname, off_i, off_i + eff_sz, eff_lt))

    for seg_i, seg in enumerate(plan.segments):
        if seg.kind != "extern":
            continue
        en = nmap.get(seg.node_ids[0]) if seg.node_ids else None
        if not isinstance(en, MegaExternNode):
            continue
        req_ws = int(en.workspace_bytes)
        if req_ws > 0:
            if en.name not in plan.workspace_offsets:
                arena_aliasing_free = False
                errors.append(f"Extern {en.name!r} requires {req_ws} B workspace but is missing from plan.workspace_offsets")
                continue
            ws_off = int(plan.workspace_offsets[en.name])
            if seg.workspace_offset is not None and int(seg.workspace_offset) != ws_off:
                arena_aliasing_free = False
                errors.append(
                    f"Extern {en.name!r} segment.workspace_offset={seg.workspace_offset} != plan.workspace_offsets[{en.name!r}]={ws_off}"
                )
            if ws_off < 0 or (ws_off % req_align) != 0:
                alignment_256b_ok = False
                errors.append(f"Extern {en.name!r} workspace offset {ws_off} is not 256-byte aligned")
            if ws_off + req_ws > int(plan.total_arena_bytes):
                arena_aliasing_free = False
                errors.append(
                    f"Extern {en.name!r} workspace [{ws_off}, {ws_off + req_ws}) exceeds total_arena_bytes={plan.total_arena_bytes}"
                )
            arena_slices.append(("workspace", en.name, ws_off, ws_off + req_ws, (seg_i, seg_i)))

    # Exhaustive O(N^2) pairwise cross-segment overlap check across ALL buffers and extern workspaces
    for i in range(len(arena_slices)):
        ik, iname, ioff, iend, ilt = arena_slices[i]
        for j in range(i + 1, len(arena_slices)):
            jk, jname, joff, jend, jlt = arena_slices[j]
            if _hybrid_intervals_overlap(ilt, jlt):
                if ioff < jend and joff < iend:
                    arena_aliasing_free = False
                    errors.append(
                        f"Cross-segment arena aliasing detected: {ik} {iname!r} [{ioff}, {iend}) "
                        f"liveness={ilt} overlaps {jk} {jname!r} [{joff}, {jend}) liveness={jlt}"
                    )

    # Structural check on emitted CUDA-Graph host harness
    harness = str(getattr(hybrid_emit, "host_harness_cpp", "") or "")
    if not harness:
        errors.append("Missing host_harness_cpp in MegaHybridEmitResult")
    else:
        for req_tok in ("cudaStreamBeginCapture", "cudaStreamEndCapture", "cudaGraphInstantiate", "cudaGraphLaunch"):
            if req_tok not in harness:
                errors.append(f"Host harness missing required CUDA-Graph API call {req_tok!r}")

    # 3. Per-segment strict_v1 tile verification across all Bean segments
    all_segments_passed = True
    for seg in plan.segments:
        if seg.kind != "bean_segment":
            continue
        sid = seg.segment_id
        seg_cu = hybrid_emit.segment_cu_sources.get(sid)
        if not seg_cu:
            all_segments_passed = False
            errors.append(f"Missing emitted CUDA source for Bean segment {sid!r}")
            segment_results[sid] = {"passed": False, "error": "missing segment_cu_source"}
            continue

        try:
            sgraph = build_segment_subgraph(graph, seg)
            tile_modules, _exp_srcs, _t_contracts, _t_fps = _lower_unique_ops(sgraph, eff_env, arch=arch)
            unique_ops = sgraph.unique_op_nodes()
        except Exception as exc:
            all_segments_passed = False
            errors.append(f"Segment {sid!r} lowering/subgraph reconstruction failed: {exc}")
            segment_results[sid] = {"passed": False, "error": str(exc)}
            continue

        audit = audit_emitted_mega_cuda(seg_cu, sorted(unique_ops.keys()))
        seg_errs: List[str] = list(audit.issues)
        per_tile_strict: Dict[str, bool] = {}

        if verify_tiles_strict_v1:
            def _check_tile(op_name: str) -> Tuple[str, bool, str]:
                prog, km = tile_modules[op_name]
                recon_cu, _bsha, t_iss = reconstruct_standalone_from_extracted_tile(seg_cu, op_name, km)
                if recon_cu is None or t_iss:
                    return op_name, False, "; ".join(t_iss) or "tile extraction failed"
                res = verify_ml_strict(prog, km, recon_cu, kernel_name=op_name)
                return op_name, bool(res.ok), str(res.error or "")

            with ThreadPoolExecutor(max_workers=min(8, max(1, len(unique_ops)))) as pool:
                for op_name, ok, err in pool.map(_check_tile, sorted(unique_ops.keys())):
                    per_tile_strict[op_name] = ok
                    if not ok:
                        seg_errs.append(f"Segment {sid!r} tile {op_name!r} failed strict_v1: {err[:240]}")
        else:
            for op_name in sorted(unique_ops.keys()):
                per_tile_strict[op_name] = False
            warnings.append(f"Segment {sid!r}: per-tile strict_v1 skipped (verify_tiles_strict_v1=False)")

        ptx_info: Optional[Dict[str, Any]] = None
        if run_ptxas:
            kname = f"bean_mega_{sid}_kernel"
            ptx = inspect_cuda_ptxas_resources(seg_cu, kname, arch=arch)
            ptx_info = ptx.to_dict()
            if not ptx.compiled:
                seg_errs.append(f"Segment {sid!r} nvcc ptxas failed: {ptx.error[:240]}")
            elif bool(getattr(eff_env, "zero_spill", True)) and ptx.total_device_spill_bytes > 0:
                seg_errs.append(
                    f"Segment {sid!r} ptxas detected {ptx.total_device_spill_bytes} B spills"
                )

        seg_ok = (
            audit.ok
            and (len(seg_errs) == 0)
            and (all(per_tile_strict.values()) if verify_tiles_strict_v1 else True)
        )
        if not seg_ok:
            all_segments_passed = False
            errors.extend(seg_errs)
        segment_results[sid] = {
            "passed": seg_ok,
            "node_ids": list(seg.node_ids),
            "per_tile_strict_v1": per_tile_strict,
            "audit_ok": audit.ok,
            "ptxas": ptx_info,
            "errors": seg_errs,
        }

    # 4. Differential equivalence check against reference_all_bean when sample_inputs provided
    reference_equiv_checked = False
    if sample_inputs is not None:
        missing_fb = [en.name for en in extern_nodes if en.fallback_bean_spec is None]
        if missing_fb:
            warnings.append(
                f"Skipped reference_all_bean differential check: extern node(s) {missing_fb} lack fallback_bean_spec"
            )
        else:
            try:
                hybrid_cpu = execute_mega_hybrid_reference_cpu(graph, sample_inputs, dims)
                plan_cpu = _execute_plan_order_reference_cpu(graph, plan, sample_inputs, dims)
                # Build/run pure-Bean reference graph whenever all fallbacks are source strings
                ref_cpu: Optional[Dict[str, Any]] = None
                if all(isinstance(en.fallback_bean_spec, str) for en in extern_nodes):
                    ref_graph = build_reference_all_bean_graph(graph, dims)
                    ref_cpu = execute_mega_hybrid_reference_cpu(ref_graph, sample_inputs, dims)
                if getattr(hybrid_emit, "reference_all_bean_graph", None) is not None:
                    emitted_ref_cpu = execute_mega_hybrid_reference_cpu(
                        hybrid_emit.reference_all_bean_graph, sample_inputs, dims
                    )
                else:
                    emitted_ref_cpu = None

                # Determine buffers to compare (outputs + written caller buffers)
                cmp_bufs: Set[str] = {b.name for b in graph.buffers if b.kind == "output"}
                if not cmp_bufs:
                    for n in graph.all_nodes():
                        _, ws, _, _ = _node_read_write_buffers(n)
                        cmp_bufs.update(ws)

                def _compare_maps(label: str, lhs: Dict[str, Any], rhs: Dict[str, Any]) -> None:
                    for bn in sorted(cmp_bufs):
                        if bn not in lhs or bn not in rhs:
                            errors.append(f"Differential check ({label}) missing output buffer {bn!r}")
                            continue
                        la, lb = lhs[bn], rhs[bn]
                        if len(la) != len(lb):
                            errors.append(
                                f"Differential check ({label}) length mismatch on {bn!r}: {len(la)} != {len(lb)}"
                            )
                            continue
                        max_diff = 0.0
                        for idx_v, (va, vb) in enumerate(zip(la, lb)):
                            fa, fb = float(va), float(vb)
                            if not (math.isfinite(fa) and math.isfinite(fb)):
                                errors.append(f"Differential check ({label}) non-finite value on {bn!r}[{idx_v}]")
                                break
                            diff = abs(fa - fb)
                            tol = 1e-5 + 1e-5 * max(abs(fa), abs(fb))
                            if diff > tol:
                                max_diff = max(max_diff, diff)
                        if max_diff > 0.0:
                            errors.append(
                                f"Differential check ({label}) value mismatch on {bn!r}: max_diff={max_diff:.3e}"
                            )

                _compare_maps("plan_order_vs_hybrid_cpu", plan_cpu, hybrid_cpu)
                if ref_cpu is not None:
                    _compare_maps("reference_all_bean_vs_hybrid_cpu", ref_cpu, hybrid_cpu)
                if emitted_ref_cpu is not None:
                    _compare_maps("emitted_reference_all_bean_vs_hybrid_cpu", emitted_ref_cpu, hybrid_cpu)
                reference_equiv_checked = True
            except Exception as exc:
                errors.append(f"Differential reference_all_bean check failed: {exc}")

    # 5. Explicit formal trust boundary: NEVER claim target_validator_v1 when extern nodes exist!
    if extern_assumed:
        cert_tier = "extern_assumed_abi"
        warnings.append(
            f"Explicit trust boundary: extern node(s) {list(extern_assumed)} are certified under "
            f"cert_tier='extern_assumed_abi' (NOT target_validator_v1)"
        )
    else:
        cert_tier = (
            "target_validator_v1"
            if (verify_tiles_strict_v1 and all_segments_passed)
            else "structural_only"
        )

    passed = (
        (len(errors) == 0)
        and acyclicity_ok
        and arena_aliasing_free
        and alignment_256b_ok
        and all_segments_passed
    )
    return MegaHybridVerifyResult(
        passed=passed,
        cert_tier=cert_tier,
        extern_nodes_assumed_abi=extern_assumed,
        segment_results=segment_results,
        arena_aliasing_free=arena_aliasing_free,
        alignment_256b_ok=alignment_256b_ok,
        acyclicity_ok=acyclicity_ok,
        reference_equiv_checked=reference_equiv_checked,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
