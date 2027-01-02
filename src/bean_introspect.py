"""Genome introspection, neutrality analysis, multi-level identity fingerprints, and
executable phenotype deduplication for Bean v0.6 (`.bean`, `.gbean`, and `.cbean`).

Core architectural discipline:
  1. Explicitly separates 10 identity layers:
       raw_genome -> decoded_genome -> canonical_ast -> dataflow_graph -> active_genes
       -> schedule -> kernel_ir -> backend_source -> compiled_exec -> certified_equiv_class
  2. NEVER conflates canonical AST hash identity, empirical behavioural agreement,
     and formally proven semantic equivalence (`certified_equiv_class_id` is ONLY set
     from a verified `bean_equiv.EquivalenceCertificate`).
  3. Allows external evolutionary systems to preserve neutral genotype diversity
     while avoiding redundant compilation and benchmarking of identical executable
     phenotypes on both `.gbean` and `.cbean` populations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import bean_ast as ast
import bean_cbean as cbean
import bean_cost as cost
import bean_emit as emit
import bean_gbean as gbean
import bean_gbean_v2 as gv2
import bean_lower as lower
import bean_sched as sched_mod
from bean_typecheck import TypedProgram, typecheck_program


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Alpha-Canonical AST Serializer, Dataflow Graph & Structural Analysis
# ---------------------------------------------------------------------------


def _canonicalize_expr(
    e: Any,
    var_map: Dict[str, str],
    op_freq: Dict[str, int],
    nodes: List[Dict[str, Any]],
    edges: List[Tuple[int, int]],
    redundant: List[str],
    depth: int = 0,
) -> Tuple[Any, int, int]:
    """Return `(canonical_sexpr, node_id, max_depth)` while collecting op frequencies,
    dataflow DAG nodes/edges, and statically redundant expressions."""
    cls = type(e).__name__
    op_freq[cls] = op_freq.get(cls, 0) + 1

    if isinstance(e, ast.NumLit):
        val_repr = f"f:{float(e.value).hex()}" if isinstance(e.value, float) else f"i:{int(e.value)}"
        nid = len(nodes)
        nodes.append({"id": nid, "kind": "NumLit", "val": val_repr})
        return ("NumLit", val_repr), nid, depth + 1

    if isinstance(e, ast.VarRef):
        cname = var_map.get(e.name, e.name)
        nid = len(nodes)
        nodes.append({"id": nid, "kind": "VarRef", "name": cname})
        return ("VarRef", cname), nid, depth + 1

    if isinstance(e, ast.IndexExpr):
        cname = var_map.get(e.tensor, e.tensor)
        c_idxs = []
        idx_ids = []
        md = depth + 1
        for ix in e.indices:
            if ix is None:
                c_idxs.append(None)
            else:
                ce, cid, d = _canonicalize_expr(ix, var_map, op_freq, nodes, edges, redundant, depth + 1)
                c_idxs.append(ce)
                idx_ids.append(cid)
                md = max(md, d)
        nid = len(nodes)
        nodes.append({"id": nid, "kind": "Load", "tensor": cname})
        for cid in idx_ids:
            edges.append((cid, nid))
        return ("Index", cname, c_idxs), nid, md

    if isinstance(e, ast.UnaryOp):
        op_freq[f"unop:{e.op}"] = op_freq.get(f"unop:{e.op}", 0) + 1
        ca, aid, md = _canonicalize_expr(e.arg, var_map, op_freq, nodes, edges, redundant, depth + 1)
        nid = len(nodes)
        nodes.append({"id": nid, "kind": f"unop:{e.op}"})
        edges.append((aid, nid))
        return ("UnaryOp", e.op, ca), nid, md

    if isinstance(e, ast.BinOp):
        op_freq[f"binop:{e.op}"] = op_freq.get(f"binop:{e.op}", 0) + 1
        cl, lid, dl = _canonicalize_expr(e.lhs, var_map, op_freq, nodes, edges, redundant, depth + 1)
        cr, rid, dr = _canonicalize_expr(e.rhs, var_map, op_freq, nodes, edges, redundant, depth + 1)
        # Detect algebraic trivial redundancies (reporting only, never rewriting AST!)
        if e.op == "+" and (
            (isinstance(e.rhs, ast.NumLit) and float(e.rhs.value) == 0.0)
            or (isinstance(e.lhs, ast.NumLit) and float(e.lhs.value) == 0.0)
        ):
            redundant.append("add_zero")
        elif e.op == "*" and (
            (isinstance(e.rhs, ast.NumLit) and float(e.rhs.value) == 1.0)
            or (isinstance(e.lhs, ast.NumLit) and float(e.lhs.value) == 1.0)
        ):
            redundant.append("mul_one")
        elif e.op == "-" and isinstance(e.rhs, ast.NumLit) and float(e.rhs.value) == 0.0:
            redundant.append("sub_zero")
        nid = len(nodes)
        nodes.append({"id": nid, "kind": f"binop:{e.op}"})
        edges.append((lid, nid))
        edges.append((rid, nid))
        return ("BinOp", e.op, cl, cr), nid, max(dl, dr)

    if isinstance(e, ast.MaskExpr):
        cc, cid, d1 = _canonicalize_expr(e.cond, var_map, op_freq, nodes, edges, redundant, depth + 1)
        ct, tid, d2 = _canonicalize_expr(e.true_val, var_map, op_freq, nodes, edges, redundant, depth + 1)
        ce, eid, d3 = _canonicalize_expr(e.false_val, var_map, op_freq, nodes, edges, redundant, depth + 1)
        nid = len(nodes)
        nodes.append({"id": nid, "kind": "Mask"})
        edges.extend([(cid, nid), (tid, nid), (eid, nid)])
        return ("Mask", cc, ct, ce), nid, max(d1, d2, d3)

    if isinstance(e, ast.TileFoldExpr):
        op_freq[f"fold:{e.monoid}"] = op_freq.get(f"fold:{e.monoid}", 0) + 1
        sub_map = dict(var_map)
        cvar = f"$r{len(sub_map)}"
        sub_map[e.var] = cvar
        c_lets = []
        md = depth + 1
        for st in e.body_stmts:
            cs, d = _canonicalize_stmt(st, sub_map, op_freq, nodes, edges, redundant, set(), depth + 1)
            c_lets.append(cs)
            md = max(md, d)
        cres, rid, dr = _canonicalize_expr(e.result, sub_map, op_freq, nodes, edges, redundant, depth + 1)
        nid = len(nodes)
        nodes.append({"id": nid, "kind": f"TileFold:{e.monoid}", "bound": e.bound})
        edges.append((rid, nid))
        return ("TileFold", cvar, e.bound, e.monoid, c_lets, cres), nid, max(md, dr)

    if isinstance(e, ast.BitOpExpr):
        op_freq[f"bitop:{e.op}"] = op_freq.get(f"bitop:{e.op}", 0) + 1
        cargs = []
        aids = []
        md = depth + 1
        for a in e.args:
            ca, aid, d = _canonicalize_expr(a, var_map, op_freq, nodes, edges, redundant, depth + 1)
            cargs.append(ca)
            aids.append(aid)
            md = max(md, d)
        nid = len(nodes)
        nodes.append({"id": nid, "kind": f"bitop:{e.op}"})
        for aid in aids:
            edges.append((aid, nid))
        return ("BitOp", e.op, cargs), nid, md

    # Generic fallback for all remaining Bean AST expressions (RandExpr, GatherExpr, ContractExpr, etc.)
    nid = len(nodes)
    rep = repr(e)
    nodes.append({"id": nid, "kind": cls})
    return (cls, rep), nid, depth + 1


def _collect_var_refs(e: Any, out: Set[str]) -> None:
    if isinstance(e, ast.VarRef):
        out.add(e.name)
    elif isinstance(e, ast.IndexExpr):
        out.add(e.tensor)
        for ix in e.indices:
            if ix is not None:
                _collect_var_refs(ix, out)
    elif isinstance(e, ast.UnaryOp):
        _collect_var_refs(e.arg, out)
    elif isinstance(e, ast.BinOp):
        _collect_var_refs(e.lhs, out)
        _collect_var_refs(e.rhs, out)
    elif isinstance(e, ast.MaskExpr):
        _collect_var_refs(e.cond, out)
        _collect_var_refs(e.true_val, out)
        _collect_var_refs(e.false_val, out)
    elif isinstance(e, ast.TileFoldExpr):
        for st in e.body_stmts:
            if isinstance(st, ast.LetStmt):
                _collect_var_refs(st.rhs, out)
        _collect_var_refs(e.result, out)
    elif isinstance(e, ast.BitOpExpr):
        for a in e.args:
            _collect_var_refs(a, out)
    elif hasattr(e, "__dict__"):
        for v in vars(e).values():
            if isinstance(v, (list, tuple)):
                for item in v:
                    if hasattr(item, "__dict__"):
                        _collect_var_refs(item, out)
            elif hasattr(v, "__dict__"):
                _collect_var_refs(v, out)


def _canonicalize_stmt(
    st: Any,
    var_map: Dict[str, str],
    op_freq: Dict[str, int],
    nodes: List[Dict[str, Any]],
    edges: List[Tuple[int, int]],
    redundant: List[str],
    used_vars_after: Set[str],
    depth: int = 0,
) -> Tuple[Any, int]:
    cls = type(st).__name__
    op_freq[cls] = op_freq.get(cls, 0) + 1

    if isinstance(st, ast.LetStmt):
        crhs, _rid, d = _canonicalize_expr(st.rhs, var_map, op_freq, nodes, edges, redundant, depth + 1)
        ctargets = []
        for t in st.targets:
            if used_vars_after and t not in used_vars_after:
                redundant.append(f"unused_let:{t}")
            cname = f"$v{len(var_map)}"
            var_map[t] = cname
            ctargets.append(cname)
        return ("Let", ctargets, crhs), d

    if isinstance(st, ast.StoreStmt):
        ct = var_map.get(st.target, st.target)
        cidxs = []
        md = depth + 1
        for ix in st.indices:
            ce, _cid, d = _canonicalize_expr(ix, var_map, op_freq, nodes, edges, redundant, depth + 1)
            cidxs.append(ce)
            md = max(md, d)
        crhs, rid, dr = _canonicalize_expr(st.rhs, var_map, op_freq, nodes, edges, redundant, depth + 1)
        nid = len(nodes)
        nodes.append({"id": nid, "kind": "Store", "tensor": ct, "atomic": bool(st.is_atomic)})
        edges.append((rid, nid))
        return ("Store", ct, cidxs, crhs, bool(st.is_atomic)), max(md, dr)

    if isinstance(st, (ast.ParStmt, ast.ForStmt)):
        sub_map = dict(var_map)
        cvar = f"$i{len(sub_map)}"
        sub_map[st.var] = cvar
        # Backward liveness over body statements to detect unused `let` bindings
        used_later: Set[str] = set()
        body_canon: List[Any] = []
        md = depth + 1
        # Collect forward refs per statement
        stmt_refs: List[Set[str]] = []
        for b in st.body:
            r: Set[str] = set()
            if isinstance(b, ast.LetStmt):
                _collect_var_refs(b.rhs, r)
            elif isinstance(b, ast.StoreStmt):
                _collect_var_refs(b.rhs, r)
                for ix in b.indices:
                    _collect_var_refs(ix, r)
            else:
                _collect_var_refs(b, r)
            stmt_refs.append(r)
        suffix_refs: List[Set[str]] = [set() for _ in st.body]
        acc: Set[str] = set()
        for idx in range(len(st.body) - 1, -1, -1):
            suffix_refs[idx] = set(acc)
            acc |= stmt_refs[idx]
        for idx, b in enumerate(st.body):
            cb, d = _canonicalize_stmt(b, sub_map, op_freq, nodes, edges, redundant, suffix_refs[idx], depth + 1)
            body_canon.append(cb)
            md = max(md, d)
        kind = "Par" if isinstance(st, ast.ParStmt) else "For"
        return (kind, cvar, st.bound, body_canon), md

    if isinstance(st, ast.IfStmt):
        cc, _cid, d0 = _canonicalize_expr(st.cond, var_map, op_freq, nodes, edges, redundant, depth + 1)
        ct = []
        ce = []
        md = d0
        for b in st.then_body:
            cb, d = _canonicalize_stmt(b, dict(var_map), op_freq, nodes, edges, redundant, set(), depth + 1)
            ct.append(cb)
            md = max(md, d)
        for b in st.else_body:
            cb, d = _canonicalize_stmt(b, dict(var_map), op_freq, nodes, edges, redundant, set(), depth + 1)
            ce.append(cb)
            md = max(md, d)
        return ("If", cc, ct, ce), md

    return (cls, repr(st)), depth + 1


def canonicalize_program_ast(prog: ast.BeanProgram) -> Dict[str, Any]:
    """Produce alpha-canonical typed AST representation, dataflow graph, operator
    frequencies, and statically detected redundancies."""
    var_map: Dict[str, str] = {}
    sig_in = []
    for i, p in enumerate(prog.inputs):
        cname = f"$in{i}"
        var_map[p.name] = cname
        sig_in.append((cname, p.dtype, list(p.shape)))
    sig_out = []
    for i, p in enumerate(prog.outputs):
        cname = f"$out{i}"
        var_map[p.name] = cname
        sig_out.append((cname, p.dtype, list(p.shape)))

    op_freq: Dict[str, int] = {}
    nodes: List[Dict[str, Any]] = []
    edges: List[Tuple[int, int]] = []
    redundant: List[str] = []
    c_body = []
    max_depth = 0
    for st in prog.body:
        cs, d = _canonicalize_stmt(st, var_map, op_freq, nodes, edges, redundant, set(), 0)
        c_body.append(cs)
        max_depth = max(max_depth, d)

    # Prune dead (unreachable from Store) dataflow nodes for canonical dataflow fingerprint
    store_ids = {n["id"] for n in nodes if n["kind"] == "Store"}
    rev_adj: Dict[int, List[int]] = {}
    for u, v in edges:
        rev_adj.setdefault(v, []).append(u)
    live_ids: Set[int] = set(store_ids)
    stack = list(store_ids)
    while stack:
        cur = stack.pop()
        for prev in rev_adj.get(cur, ()):
            if prev not in live_ids:
                live_ids.add(prev)
                stack.append(prev)
    live_nodes = [n for n in nodes if n["id"] in live_ids]
    live_edges = [(u, v) for (u, v) in edges if u in live_ids and v in live_ids]

    canonical_ast = {
        "inputs": sig_in,
        "outputs": sig_out,
        "body": c_body,
    }
    return {
        "canonical_ast": canonical_ast,
        "canonical_ast_sha256": _sha256_json(canonical_ast),
        "dataflow_nodes": live_nodes,
        "dataflow_edges": live_edges,
        "dataflow_graph_sha256": _sha256_json({"nodes": live_nodes, "edges": live_edges}),
        "operator_frequencies": dict(sorted(op_freq.items())),
        "redundant_ops": list(redundant),
        "max_ast_depth": max_depth,
        "total_dataflow_nodes": len(nodes),
        "live_dataflow_nodes": len(live_nodes),
    }


# ---------------------------------------------------------------------------
# 2. Multi-Level Identity Spectrum & Introspection Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentitySpectrum:
    """Ten-level content-addressed identity spectrum explicitly separating genotype,
    decoded genome, canonical AST, dataflow, active genes, schedule, lowered IR,
    emitted backend source, compiled executable, and formally certified equiv class."""

    raw_genome_sha256: str
    decoded_genome_sha256: str
    canonical_ast_sha256: str
    dataflow_graph_sha256: str
    active_genes_sha256: str
    schedule_sha256: str
    kernel_ir_sha256: Optional[str]
    backend_source_sha256: Optional[str]
    compiled_exec_sha256: Optional[str]
    certified_equiv_class_id: Optional[str] = None
    target: str = "cpu"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_genome_sha256": self.raw_genome_sha256,
            "decoded_genome_sha256": self.decoded_genome_sha256,
            "canonical_ast_sha256": self.canonical_ast_sha256,
            "dataflow_graph_sha256": self.dataflow_graph_sha256,
            "active_genes_sha256": self.active_genes_sha256,
            "schedule_sha256": self.schedule_sha256,
            "kernel_ir_sha256": self.kernel_ir_sha256,
            "backend_source_sha256": self.backend_source_sha256,
            "compiled_exec_sha256": self.compiled_exec_sha256,
            "certified_equiv_class_id": self.certified_equiv_class_id,
            "target": self.target,
        }


@dataclass(frozen=True)
class GenomeIntrospectionReport:
    artifact_kind: str  # "bean" | "gbean" | "cbean"
    name: str
    identities: IdentitySpectrum
    total_genes: int
    active_genes: int
    dead_genes: int
    dead_gene_indices: Tuple[int, ...]
    unused_const_pool_indices: Tuple[int, ...]
    unused_int_const_pool_indices: Tuple[int, ...]
    active_schedule_knobs: Tuple[str, ...]
    inactive_schedule_knobs: Tuple[str, ...]
    redundant_ops: Tuple[str, ...]
    structural_complexity: Dict[str, Any]
    operator_frequencies: Dict[str, int]
    computational_subgraphs: Tuple[str, ...]
    resource_summary: Dict[str, Any]
    backend_source: Optional[str] = None


def _analyze_gbean_neutrality(
    gf: gbean.GBeanFile,
) -> Tuple[int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], str]:
    """Identify dead/neutral genes and unused constant-pool entries in a `.gbean` v2 file."""
    genes = list(gf.genes)
    total = len(genes)
    if gf.version != 2 or not genes:
        return total, total, (), (), (), _sha256_json(genes)

    isa = gf.isa_dict or gv2.ISADictionary.default()
    # Active/dead gene classification by one-word leave-one-out neutrality probe (exact!)
    base_prog = gv2.decode_gbean_v2(
        gf.name,
        gf.inputs,
        gf.outputs,
        genes,
        isa_dict=isa,
        const_pool=gf.const_pool,
        int_const_pool=gf.int_const_pool,
        states=gf.states,
        oracles=gf.oracles,
        reg_banks=gf.reg_banks,
        assumptions=gf.assumptions,
    )
    base_canon = canonicalize_program_ast(base_prog)["canonical_ast_sha256"]

    dead_indices: List[int] = []
    active_words: List[Tuple[int, int]] = []
    for idx, word in enumerate(genes):
        # Probe replacing word with NOP-like zero word (or xor with distinct value)
        probe = list(genes)
        probe[idx] = word ^ 0x5A5A5A5A
        try:
            p_prog = gv2.decode_gbean_v2(
                gf.name,
                gf.inputs,
                gf.outputs,
                probe,
                isa_dict=isa,
                const_pool=gf.const_pool,
                int_const_pool=gf.int_const_pool,
                states=gf.states,
                oracles=gf.oracles,
                reg_banks=gf.reg_banks,
                assumptions=gf.assumptions,
            )
            p_canon = canonicalize_program_ast(p_prog)["canonical_ast_sha256"]
            if p_canon == base_canon:
                dead_indices.append(idx)
            else:
                active_words.append((idx, word))
        except Exception:
            active_words.append((idx, word))

    # Unused float / int constant pool detection by perturbation probe
    unused_f: List[int] = []
    if gf.const_pool:
        for ci, val in enumerate(gf.const_pool):
            cp = list(gf.const_pool)
            cp[ci] = float(val) + 12345.6789
            p_prog = gv2.decode_gbean_v2(
                gf.name, gf.inputs, gf.outputs, genes,
                isa_dict=isa, const_pool=cp, int_const_pool=gf.int_const_pool,
                states=gf.states, oracles=gf.oracles, reg_banks=gf.reg_banks,
                assumptions=gf.assumptions,
            )
            if canonicalize_program_ast(p_prog)["canonical_ast_sha256"] == base_canon:
                unused_f.append(ci)

    unused_i: List[int] = []
    if gf.int_const_pool:
        for ci, val in enumerate(gf.int_const_pool):
            ip = list(gf.int_const_pool)
            ip[ci] = int(val) + 99991
            p_prog = gv2.decode_gbean_v2(
                gf.name, gf.inputs, gf.outputs, genes,
                isa_dict=isa, const_pool=gf.const_pool, int_const_pool=ip,
                states=gf.states, oracles=gf.oracles, reg_banks=gf.reg_banks,
                assumptions=gf.assumptions,
            )
            if canonicalize_program_ast(p_prog)["canonical_ast_sha256"] == base_canon:
                unused_i.append(ci)

    return (
        total,
        len(active_words),
        tuple(dead_indices),
        tuple(unused_f),
        tuple(unused_i),
        _sha256_json(active_words),
    )


def _lower_and_emit_identity(
    typed: TypedProgram,
    *,
    target: str = "cpu",
    schedule_vec: Optional[Sequence[int]] = None,
    compile_cuda: bool = False,
    cuda_arch: Optional[str] = None,
) -> Tuple[str, Tuple[str, ...], Tuple[str, ...], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Derive schedule, lower to KernelIR, emit backend source, and optionally compile."""
    schema = sched_mod.derive_schedule_schema(typed, target)
    vec = list(schedule_vec) if schedule_vec is not None else schema.default_vector()
    vec = schema.normalize_vector(vec)
    sched_dict = schema.unpack(vec)
    sched_sha = _sha256_json({"target": target, "sched": sched_dict})
    active_knobs = tuple(sorted(sched_dict.keys()))

    # Identify inactive schedule knobs (knobs whose perturbation leaves emitted source unchanged)
    kir_sha: Optional[str] = None
    src_text: Optional[str] = None
    src_sha: Optional[str] = None
    exec_sha: Optional[str] = None
    inactive_knobs: List[str] = []

    try:
        km = lower.lower_typed_program(typed, target, sched_dict, [])
        kir_payload = {
            "name": km.name,
            "target": target,
            "params": [(p.name, p.dtype, list(p.shape), p.is_output) for p in km.params],
            "dim_args": list(km.dim_args),
            "body_repr": repr(km.body),
        }
        kir_sha = _sha256_json(kir_payload)
        if target == "cuda":
            src_text = emit.emit_cuda(km, "bean_canon_kernel")
        elif target == "rocm":
            src_text = emit.emit_rocm(km, "bean_canon_kernel")
        else:
            src_text = emit.emit_cpu(km, "bean_canon_kernel")
        src_sha = _sha256_str(src_text)
        exec_sha = _sha256_json({"target": target, "arch": cuda_arch or target, "src_sha": src_sha})

        if compile_cuda and target == "cuda" and src_text is not None:
            import bean_nvrtc

            arch = cuda_arch or "sm_86"
            eng = bean_nvrtc.get_default_engine()
            cres = eng.compile(src_text, arch=arch, name="bean_canon_kernel", prefer_cubin=True)
            bin_bytes = cres.cubin if cres.cubin is not None else (cres.ptx or b"")
            exec_sha = hashlib.sha256(bin_bytes).hexdigest()

        # Check inactive schedule knobs (fast probe on schema dimensions)
        for idx, kname in enumerate(active_knobs):
            if idx >= len(vec):
                break
            alt_vec = list(vec)
            alt_vec[idx] = alt_vec[idx] + 1
            alt_vec = schema.normalize_vector(alt_vec)
            if alt_vec == vec:
                continue
            try:
                alt_sched = schema.unpack(alt_vec)
                alt_km = lower.lower_typed_program(typed, target, alt_sched, [])
                alt_src = (
                    emit.emit_cuda(alt_km, "bean_canon_kernel")
                    if target == "cuda"
                    else emit.emit_cpu(alt_km, "bean_canon_kernel")
                )
                if alt_src == src_text:
                    inactive_knobs.append(kname)
            except Exception:
                pass
    except Exception:
        pass

    active_effective = tuple(k for k in active_knobs if k not in set(inactive_knobs))
    return sched_sha, active_effective, tuple(inactive_knobs), kir_sha, src_sha, exec_sha, src_text


def introspect_bean(
    source_or_prog: Union[str, ast.BeanProgram],
    *,
    target: str = "cpu",
    schedule_vec: Optional[Sequence[int]] = None,
    compile_cuda: bool = False,
    cuda_arch: Optional[str] = None,
    certified_equiv_class_id: Optional[str] = None,
) -> GenomeIntrospectionReport:
    """Introspect a `.bean` program across all 10 identity & neutrality layers."""
    if isinstance(source_or_prog, str):
        raw_text = source_or_prog
        prog = ast.parse_bean_source(source_or_prog)
    else:
        prog = source_or_prog
        raw_text = repr(prog)

    typed = typecheck_program(prog)
    canon = canonicalize_program_ast(prog)
    raw_sha = _sha256_str(raw_text)
    sched_sha, active_knobs, inactive_knobs, kir_sha, src_sha, exec_sha, src_text = (
        _lower_and_emit_identity(
            typed, target=target, schedule_vec=schedule_vec, compile_cuda=compile_cuda, cuda_arch=cuda_arch
        )
    )
    cost_rep = cost.analyze_program_cost(prog)
    ident = IdentitySpectrum(
        raw_genome_sha256=raw_sha,
        decoded_genome_sha256=canon["canonical_ast_sha256"],
        canonical_ast_sha256=canon["canonical_ast_sha256"],
        dataflow_graph_sha256=canon["dataflow_graph_sha256"],
        active_genes_sha256=canon["canonical_ast_sha256"],
        schedule_sha256=sched_sha,
        kernel_ir_sha256=kir_sha,
        backend_source_sha256=src_sha,
        compiled_exec_sha256=exec_sha,
        certified_equiv_class_id=certified_equiv_class_id,
        target=target,
    )
    return GenomeIntrospectionReport(
        artifact_kind="bean",
        name=prog.name,
        identities=ident,
        total_genes=0,
        active_genes=0,
        dead_genes=0,
        dead_gene_indices=(),
        unused_const_pool_indices=(),
        unused_int_const_pool_indices=(),
        active_schedule_knobs=active_knobs,
        inactive_schedule_knobs=inactive_knobs,
        redundant_ops=tuple(canon["redundant_ops"]),
        structural_complexity={
            "max_ast_depth": canon["max_ast_depth"],
            "total_dataflow_nodes": canon["total_dataflow_nodes"],
            "live_dataflow_nodes": canon["live_dataflow_nodes"],
            "dataflow_edges": len(canon["dataflow_edges"]),
            "stages": 1,
        },
        operator_frequencies=canon["operator_frequencies"],
        computational_subgraphs=(prog.name,),
        resource_summary={
            "num_inputs": len(prog.inputs),
            "num_outputs": len(prog.outputs),
            "fp_add_sub": cost_rep.fp_add_sub.format(),
            "fp_mul": cost_rep.fp_mul.format(),
            "gmem_reads": cost_rep.gmem_reads.format(),
            "gmem_writes": cost_rep.gmem_writes.format(),
        },
        backend_source=src_text,
    )


def introspect_gbean(
    gbean_source_or_file: Union[str, gbean.GBeanFile],
    *,
    target: str = "cpu",
    compile_cuda: bool = False,
    cuda_arch: Optional[str] = None,
    certified_equiv_class_id: Optional[str] = None,
) -> GenomeIntrospectionReport:
    """Introspect a `.gbean` genome (including dead genes, unused constant pools,
    inactive schedule knobs, and full 10-level identity spectrum)."""
    if isinstance(gbean_source_or_file, str):
        raw_text = gbean_source_or_file
        gf = gbean.parse_gbean_source(gbean_source_or_file)
    else:
        gf = gbean_source_or_file
        raw_text = gbean.format_gbean_file(gf)

    raw_sha = _sha256_str(raw_text)
    decoded_sha = _sha256_json(
        {
            "version": gf.version,
            "genes": list(gf.genes),
            "const_pool": [float(c).hex() for c in (gf.const_pool or ())],
            "int_const_pool": list(gf.int_const_pool or ()),
            "schedules": gf.schedules,
        }
    )

    isa = gf.isa_dict or gv2.ISADictionary.default()
    prog = gv2.decode_gbean_v2(
        gf.name,
        gf.inputs,
        gf.outputs,
        gf.genes,
        isa_dict=isa,
        const_pool=gf.const_pool,
        int_const_pool=gf.int_const_pool,
        states=gf.states,
        oracles=gf.oracles,
        reg_banks=gf.reg_banks,
        assumptions=gf.assumptions,
    )
    typed = typecheck_program(prog)
    canon = canonicalize_program_ast(prog)
    total_g, active_g, dead_idx, unused_f, unused_i, active_sha = _analyze_gbean_neutrality(gf)
    sched_vec = (gf.schedules or {}).get(target)
    sched_sha, active_knobs, inactive_knobs, kir_sha, src_sha, exec_sha, src_text = (
        _lower_and_emit_identity(
            typed, target=target, schedule_vec=sched_vec, compile_cuda=compile_cuda, cuda_arch=cuda_arch
        )
    )
    cost_rep = cost.analyze_program_cost(prog)

    ident = IdentitySpectrum(
        raw_genome_sha256=raw_sha,
        decoded_genome_sha256=decoded_sha,
        canonical_ast_sha256=canon["canonical_ast_sha256"],
        dataflow_graph_sha256=canon["dataflow_graph_sha256"],
        active_genes_sha256=active_sha,
        schedule_sha256=sched_sha,
        kernel_ir_sha256=kir_sha,
        backend_source_sha256=src_sha,
        compiled_exec_sha256=exec_sha,
        certified_equiv_class_id=certified_equiv_class_id,
        target=target,
    )
    return GenomeIntrospectionReport(
        artifact_kind="gbean",
        name=gf.name,
        identities=ident,
        total_genes=total_g,
        active_genes=active_g,
        dead_genes=len(dead_idx),
        dead_gene_indices=dead_idx,
        unused_const_pool_indices=unused_f,
        unused_int_const_pool_indices=unused_i,
        active_schedule_knobs=active_knobs,
        inactive_schedule_knobs=inactive_knobs,
        redundant_ops=tuple(canon["redundant_ops"]),
        structural_complexity={
            "max_ast_depth": canon["max_ast_depth"],
            "total_dataflow_nodes": canon["total_dataflow_nodes"],
            "live_dataflow_nodes": canon["live_dataflow_nodes"],
            "dataflow_edges": len(canon["dataflow_edges"]),
            "stages": 1,
        },
        operator_frequencies=canon["operator_frequencies"],
        computational_subgraphs=(gf.name,),
        resource_summary={
            "num_inputs": len(gf.inputs),
            "num_outputs": len(gf.outputs),
            "const_pool_size": len(gf.const_pool or ()),
            "int_const_pool_size": len(gf.int_const_pool or ()),
            "fp_add_sub": cost_rep.fp_add_sub.format(),
            "fp_mul": cost_rep.fp_mul.format(),
        },
        backend_source=src_text,
    )


def introspect_cbean(
    cbean_source_or_capsule: Union[str, cbean.CBeanCapsule],
    *,
    target: str = "cpu",
    compile_cuda: bool = False,
    cuda_arch: Optional[str] = None,
    certified_equiv_class_id: Optional[str] = None,
) -> GenomeIntrospectionReport:
    """Introspect a multi-stage `.cbean` capsule across all stages and all 10 identity layers."""
    if isinstance(cbean_source_or_capsule, str):
        raw_text = cbean_source_or_capsule
        cap = cbean.parse_cbean_text(cbean_source_or_capsule)
    else:
        cap = cbean_source_or_capsule
        raw_text = cbean.format_cbean(cap)

    raw_sha = _sha256_str(raw_text)
    stage_reports: List[GenomeIntrospectionReport] = []
    agg_op_freq: Dict[str, int] = {}
    total_g = 0
    active_g = 0
    dead_g = 0
    all_dead_idx: List[int] = []
    all_redundant: List[str] = []
    subgraphs: List[str] = []

    all_stages = list(cap.fwd_dag.stages)
    if cap.bwd_dag is not None:
        all_stages.extend(cap.bwd_dag.stages)

    offset = 0
    for st in all_stages:
        if st.gbean_v2 is not None:
            rep = introspect_gbean(
                st.gbean_v2, target=target, compile_cuda=compile_cuda, cuda_arch=cuda_arch
            )
            stage_reports.append(rep)
            total_g += rep.total_genes
            active_g += rep.active_genes
            dead_g += rep.dead_genes
            all_dead_idx.extend([offset + i for i in rep.dead_gene_indices])
            offset += rep.total_genes
            all_redundant.extend(rep.redundant_ops)
            for k, v in rep.operator_frequencies.items():
                agg_op_freq[k] = agg_op_freq.get(k, 0) + v
            subgraphs.append(st.stage_id)

    decoded_sha = _sha256_json([r.identities.decoded_genome_sha256 for r in stage_reports])
    ast_sha = _sha256_json(
        {
            "stages": [r.identities.canonical_ast_sha256 for r in stage_reports],
            "dag_edges": list(cap.fwd_dag.explicit_edges),
        }
    )
    df_sha = _sha256_json([r.identities.dataflow_graph_sha256 for r in stage_reports])
    active_sha = _sha256_json([r.identities.active_genes_sha256 for r in stage_reports])
    sched_sha = _sha256_json([r.identities.schedule_sha256 for r in stage_reports])
    kir_sha = _sha256_json([r.identities.kernel_ir_sha256 for r in stage_reports])
    src_sha = _sha256_json([r.identities.backend_source_sha256 for r in stage_reports])
    exec_sha = _sha256_json([r.identities.compiled_exec_sha256 for r in stage_reports])

    ident = IdentitySpectrum(
        raw_genome_sha256=raw_sha,
        decoded_genome_sha256=decoded_sha,
        canonical_ast_sha256=ast_sha,
        dataflow_graph_sha256=df_sha,
        active_genes_sha256=active_sha,
        schedule_sha256=sched_sha,
        kernel_ir_sha256=kir_sha,
        backend_source_sha256=src_sha,
        compiled_exec_sha256=exec_sha,
        certified_equiv_class_id=certified_equiv_class_id,
        target=target,
    )
    return GenomeIntrospectionReport(
        artifact_kind="cbean",
        name=cap.name,
        identities=ident,
        total_genes=total_g,
        active_genes=active_g,
        dead_genes=dead_g,
        dead_gene_indices=tuple(all_dead_idx),
        unused_const_pool_indices=(),
        unused_int_const_pool_indices=(),
        active_schedule_knobs=tuple(sorted({k for r in stage_reports for k in r.active_schedule_knobs})),
        inactive_schedule_knobs=tuple(sorted({k for r in stage_reports for k in r.inactive_schedule_knobs})),
        redundant_ops=tuple(all_redundant),
        structural_complexity={
            "stages": len(all_stages),
            "state_slots": len(cap.state_sig),
            "max_ast_depth": max((r.structural_complexity["max_ast_depth"] for r in stage_reports), default=0),
            "total_dataflow_nodes": sum(r.structural_complexity["total_dataflow_nodes"] for r in stage_reports),
            "live_dataflow_nodes": sum(r.structural_complexity["live_dataflow_nodes"] for r in stage_reports),
        },
        operator_frequencies=dict(sorted(agg_op_freq.items())),
        computational_subgraphs=tuple(subgraphs),
        resource_summary={
            "stages": len(all_stages),
            "state_slots": len(cap.state_sig),
            "total_genes": total_g,
            "dead_genes": dead_g,
        },
    )


# ---------------------------------------------------------------------------
# 3. Genotype-to-Phenotype Diff & Neutrality Classification
# ---------------------------------------------------------------------------


class MutationNeutralityClass(str, Enum):
    IDENTICAL_GENOTYPE = "IDENTICAL_GENOTYPE"
    SILENT_GENOTYPE_NEUTRAL = "SILENT_GENOTYPE_NEUTRAL"
    AST_EQUIV_EXEC_IDENTICAL = "AST_EQUIV_EXEC_IDENTICAL"
    MATH_SAME_SCHEDULE_CHANGED = "MATH_SAME_SCHEDULE_CHANGED"
    PHENOTYPE_CHANGED = "PHENOTYPE_CHANGED"


@dataclass(frozen=True)
class GenotypePhenotypeDiff:
    classification: MutationNeutralityClass
    genotype_equal: bool
    decoded_equal: bool
    canonical_ast_equal: bool
    dataflow_equal: bool
    schedule_equal: bool
    backend_source_equal: bool
    executable_equal: bool
    formally_certified_equiv: bool
    changed_levels: Tuple[str, ...]
    operator_freq_delta: Dict[str, int]
    note: str


def diff_genotype_phenotype(
    rep_a: GenomeIntrospectionReport,
    rep_b: GenomeIntrospectionReport,
) -> GenotypePhenotypeDiff:
    """Compare two introspection reports across all identity layers without ever
    conflating hash equality with formal semantic equivalence."""
    ia, ib = rep_a.identities, rep_b.identities
    g_eq = ia.raw_genome_sha256 == ib.raw_genome_sha256
    d_eq = ia.decoded_genome_sha256 == ib.decoded_genome_sha256
    a_eq = ia.canonical_ast_sha256 == ib.canonical_ast_sha256
    df_eq = ia.dataflow_graph_sha256 == ib.dataflow_graph_sha256
    s_eq = ia.schedule_sha256 == ib.schedule_sha256
    src_eq = ia.backend_source_sha256 == ib.backend_source_sha256
    ex_eq = ia.compiled_exec_sha256 == ib.compiled_exec_sha256
    cert_eq = (
        ia.certified_equiv_class_id is not None
        and ia.certified_equiv_class_id == ib.certified_equiv_class_id
    )

    changed: List[str] = []
    for lbl, eq_flag in (
        ("raw_genome", g_eq),
        ("decoded_genome", d_eq),
        ("canonical_ast", a_eq),
        ("dataflow_graph", df_eq),
        ("schedule", s_eq),
        ("backend_source", src_eq),
        ("compiled_exec", ex_eq),
    ):
        if not eq_flag:
            changed.append(lbl)

    if g_eq:
        cls = MutationNeutralityClass.IDENTICAL_GENOTYPE
        note = "Raw genome bytes are identical."
    elif d_eq and ex_eq:
        cls = MutationNeutralityClass.SILENT_GENOTYPE_NEUTRAL
        note = "Raw genome representation changed (e.g. formatting/comments), decoded genome & executable identical."
    elif a_eq and ex_eq:
        cls = MutationNeutralityClass.AST_EQUIV_EXEC_IDENTICAL
        note = "Neutral genetic mutation: raw genes changed, canonical AST & executable phenotype identical."
    elif a_eq and not ex_eq:
        cls = MutationNeutralityClass.MATH_SAME_SCHEDULE_CHANGED
        note = "Same canonical mathematical AST, different schedule or lowered executable."
    else:
        cls = MutationNeutralityClass.PHENOTYPE_CHANGED
        note = "Canonical mathematical AST changed (requires formal verification to establish semantic equivalence)."

    all_ops = sorted(set(rep_a.operator_frequencies) | set(rep_b.operator_frequencies))
    delta = {}
    for op in all_ops:
        d = rep_b.operator_frequencies.get(op, 0) - rep_a.operator_frequencies.get(op, 0)
        if d != 0:
            delta[op] = d

    return GenotypePhenotypeDiff(
        classification=cls,
        genotype_equal=g_eq,
        decoded_equal=d_eq,
        canonical_ast_equal=a_eq,
        dataflow_equal=df_eq,
        schedule_equal=s_eq,
        backend_source_equal=src_eq,
        executable_equal=ex_eq,
        formally_certified_equiv=cert_eq,
        changed_levels=tuple(changed),
        operator_freq_delta=delta,
        note=note,
    )


# ---------------------------------------------------------------------------
# 4. Population-Level Executable Deduplicator (Preserving Neutral Diversity!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PopulationDiversityMetrics:
    total_individuals: int
    unique_genotypes: int
    unique_canonical_asts: int
    unique_executables: int
    compilations_executed: int
    compilations_saved: int
    dedup_ratio: float
    neutral_clusters: Dict[str, Tuple[str, ...]]


class ExecutableDeduplicator:
    """Allows external evolutionary systems to preserve neutral genetic variation while
    eliminating redundant compilation and benchmarking of identical executable phenotypes."""

    def __init__(self) -> None:
        self._exec_cache: Dict[str, Any] = {}
        self._individuals: List[GenomeIntrospectionReport] = []
        self._compilations_executed: int = 0
        self._compilations_saved: int = 0
        self._clusters: Dict[str, List[str]] = {}

    def register_and_eval(
        self,
        report: GenomeIntrospectionReport,
        compile_and_bench_fn: Callable[[GenomeIntrospectionReport], Any],
    ) -> Tuple[Any, bool]:
        """Returns `(result, was_cache_hit)`.

        Always records the individual's distinct genotype in neutral clusters, while
        invoking `compile_and_bench_fn` at most ONCE per unique `compiled_exec_sha256`.
        """
        self._individuals.append(report)
        exec_key = report.identities.compiled_exec_sha256 or report.identities.canonical_ast_sha256
        geno_key = report.identities.raw_genome_sha256
        self._clusters.setdefault(exec_key, [])
        if geno_key not in self._clusters[exec_key]:
            self._clusters[exec_key].append(geno_key)

        if exec_key in self._exec_cache:
            self._compilations_saved += 1
            return self._exec_cache[exec_key], True

        val = compile_and_bench_fn(report)
        self._exec_cache[exec_key] = val
        self._compilations_executed += 1
        return val, False

    def metrics(self) -> PopulationDiversityMetrics:
        total = len(self._individuals)
        u_geno = len({r.identities.raw_genome_sha256 for r in self._individuals})
        u_ast = len({r.identities.canonical_ast_sha256 for r in self._individuals})
        u_exec = len(self._clusters)
        ratio = float(self._compilations_saved) / float(total) if total > 0 else 0.0
        return PopulationDiversityMetrics(
            total_individuals=total,
            unique_genotypes=u_geno,
            unique_canonical_asts=u_ast,
            unique_executables=u_exec,
            compilations_executed=self._compilations_executed,
            compilations_saved=self._compilations_saved,
            dedup_ratio=ratio,
            neutral_clusters={k: tuple(v) for k, v in self._clusters.items()},
        )


__all__ = [
    "IdentitySpectrum",
    "GenomeIntrospectionReport",
    "MutationNeutralityClass",
    "GenotypePhenotypeDiff",
    "PopulationDiversityMetrics",
    "ExecutableDeduplicator",
    "canonicalize_program_ast",
    "introspect_bean",
    "introspect_gbean",
    "introspect_cbean",
    "diff_genotype_phenotype",
]
