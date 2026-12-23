"""Readable Bean (`.bean` / `.gbean`) -> Standalone PyTorch Decompiler / Emitter.

Translates ANY typed `BeanProgram` (both parallel ML kernels AND stateful/algorithmic
programs) into clean, standalone, human-readable PyTorch Python code (`torch.*`).
  - Zero third-party dependencies in the Bean compiler itself (pure stdlib to emit).
  - Exact reduction semantics when expressions are independent of the reduction variable
    (scalar constants, broadcasted expressions, and `OnlineSoftmax` / `OnlineLSE` denominators).
  - Generic contraction recognition: replaces broadcast-multiply-reduce expressions across
    `Sum`, `SumVec(D)`, and `OnlineSoftmax(D)` with `torch.matmul` or `torch.einsum` whenever
    mathematically valid, eliminating unnecessary 3D intermediates (`[N, M, D]`, `[BT, V, D]`).
  - Monoid-exact chunked streaming (`chunk_size`) for contracting `tile_fold`s to bound peak
    memory while preserving exact `autograd` differentiability.
  - Emits exact reproducible PyTorch/Python code for bounded stateful/algorithmic `.bean`/`.gbean`
    programs (bit-exact counter PRNG, safe indexing, population ops, read-only oracles).
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Set, Tuple

from bean_ast import (
    AbsentExpr, BeanCompileError, BeanProgram, BinOp, BitOpExpr, BlockScaleExpr, ClampExpr,
    ContractExpr, ContractSp24Expr, Expr, ForStmt, GatherExpr, IfStmt, IndexExpr, LetExpr, LetStmt,
    MaskExpr, NumLit, OracleCallExpr, OuterExpr, Param, ParStmt, PermuteExpr, PopOpExpr, RandExpr,
    SafeIdxExpr, ScanFoldExpr, SliceRange, SortExpr, Stmt, StoreStmt, TileFoldExpr, TupleExpr,
    UnaryOp, VarRef, WhileTileStmt,
)
from bean_typecheck import TypedProgram
from bean_interval import extract_fold_active_interval

_TORCH_DTYPE = {
    "f32": "torch.float32",
    "f16": "torch.float16",
    "bf16": "torch.bfloat16",
    "f8e4m3": "torch.float8_e4m3fn",
    "f8e5m2": "torch.float8_e5m2",
    "i8": "torch.int8",
    "u8": "torch.uint8",
    "i4x2": "torch.uint8",
    "f4e2m1x2": "torch.uint8",
    "i32": "torch.int32",
    "u32": "torch.uint32",
}


def _dim_expr(d: str) -> str:
    return d if d.isdigit() else d


def _shape_tuple_str(shape: Sequence[str]) -> str:
    if len(shape) == 1:
        return f"({_dim_expr(shape[0])},)"
    return "(" + ", ".join(_dim_expr(d) for d in shape) + ")"


def _emit_assume_check_lines(assumptions: Sequence[object]) -> List[str]:
    out: List[str] = []
    for clause in assumptions:
        op = getattr(clause, "op", None)
        dim = getattr(clause, "dim", "")
        val = getattr(clause, "value", 0)
        if op == "mod":
            out.append(
                f'    if ({dim} % {val}) != 0: '
                f'raise ValueError(f"Bean assume violated: {dim} % {val} == 0 (got {dim}={{{dim}}})")'
            )
        elif op == "ge":
            out.append(
                f'    if {dim} < {val}: '
                f'raise ValueError(f"Bean assume violated: {dim} >= {val} (got {dim}={{{dim}}})")'
            )
    return out


def _expr_may_fault(e: Expr) -> bool:
    """Return True if `e` contains any division, modulo, domain-restricted unary op, or nested lazy guard."""
    if isinstance(e, BinOp):
        if e.op in ("/", "floordiv", "mod", "pow", "quant_i8", "quant_f8e4m3", "quant_f8e5m2"):
            return True
        return _expr_may_fault(e.lhs) or _expr_may_fault(e.rhs)
    if isinstance(e, UnaryOp):
        if e.op in ("log", "log1p", "sqrt", "rsqrt", "exp", "expm1"):
            return True
        return _expr_may_fault(e.arg)
    if isinstance(e, BitOpExpr):
        return any(_expr_may_fault(a) for a in e.args)
    if isinstance(e, MaskExpr):
        return _expr_may_fault(e.cond) or _expr_may_fault(e.true_val) or _expr_may_fault(e.false_val)
    if isinstance(e, ClampExpr):
        return _expr_may_fault(e.expr) or _expr_may_fault(e.lo) or _expr_may_fault(e.hi)
    if isinstance(e, LetExpr):
        return any(_expr_may_fault(st.rhs) for st in e.stmts) or _expr_may_fault(e.result)
    if isinstance(e, IndexExpr):
        return any(ix is not None and _expr_may_fault(ix) for ix in e.indices)
    if isinstance(e, GatherExpr):
        return any(_expr_may_fault(ix) for ix in e.indices)
    if isinstance(e, SafeIdxExpr):
        return _expr_may_fault(e.expr)
    if isinstance(e, TupleExpr):
        return any(_expr_may_fault(el) for el in e.elems)
    if isinstance(e, OuterExpr):
        return _expr_may_fault(e.lhs) or _expr_may_fault(e.rhs)
    if isinstance(e, SortExpr):
        return _expr_may_fault(e.expr)
    return False


def _expr_has_contract(e: Expr) -> bool:
    if isinstance(e, ContractExpr):
        return True
    if isinstance(e, UnaryOp):
        return _expr_has_contract(e.arg)
    if isinstance(e, BitOpExpr):
        return any(_expr_has_contract(a) for a in e.args)
    if isinstance(e, BinOp):
        return _expr_has_contract(e.lhs) or _expr_has_contract(e.rhs)
    if isinstance(e, MaskExpr):
        return _expr_has_contract(e.cond) or _expr_has_contract(e.true_val) or _expr_has_contract(e.false_val)
    if isinstance(e, LetExpr):
        return any(_expr_has_contract(st.rhs) for st in e.stmts) or _expr_has_contract(e.result)
    if isinstance(e, TupleExpr):
        return any(_expr_has_contract(el) for el in e.elems)
    if isinstance(e, TileFoldExpr):
        return any(_stmt_has_contract(s) for s in e.body_stmts) or _expr_has_contract(e.result)
    return False


def _stmt_has_contract(st: Stmt) -> bool:
    if isinstance(st, LetStmt):
        return _expr_has_contract(st.rhs)
    if isinstance(st, StoreStmt):
        return _expr_has_contract(st.rhs)
    if isinstance(st, (ParStmt, WhileTileStmt)):
        return any(_stmt_has_contract(s) for s in st.body)
    if isinstance(st, IfStmt):
        return (
            _expr_has_contract(st.cond)
            or any(_stmt_has_contract(s) for s in st.then_body)
            or any(_stmt_has_contract(s) for s in st.else_body)
        )
    return False


def _prog_has_contract_fold(stmts: List[Stmt]) -> bool:
    for st in stmts:
        if isinstance(st, (ParStmt, WhileTileStmt)) and _prog_has_contract_fold(st.body):
            return True
        if isinstance(st, IfStmt) and (_prog_has_contract_fold(st.then_body) or _prog_has_contract_fold(st.else_body)):
            return True
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            if any(_stmt_has_contract(s) for s in st.rhs.body_stmts) or _expr_has_contract(st.rhs.result):
                return True
    return False


# ============================================================================
# Part 1: Vectorized Parallel ML Kernel -> Idiomatic, Memory-Efficient PyTorch
# ============================================================================

class _ParallelPyTorchEmitter:
    def __init__(self, tp: TypedProgram, fn_name: str):
        self.tp = tp
        self.prog = tp.program
        self.fn_name = fn_name
        self.lines: List[str] = []
        self.var_axes: Dict[str, Tuple[str, ...]] = {}
        self.var_kind: Dict[str, str] = {}     # 'f32' | 'i32' | 'bool' | 'vec:<dim>'
        self.var_dim: Dict[str, str] = {}      # loop_var -> dim_symbol
        self.emitted_aranges: Set[str] = set()
        self.arange_decls: List[str] = []
        self.tmp_cnt = 0
        self.needs_tensor_helpers = False
        self.has_chunkable_fold = _prog_has_contract_fold(self.prog.body)
        # Active chunk slice mapping: fold_var -> ("_c0", "_c1") when emitting inside a chunked fold
        self.chunk_slice: Dict[str, Tuple[str, str]] = {}
        # Active lazy branch guard (boolean mask variable name and its axis tuple)
        self._guard_var: Optional[str] = None
        self._guard_axes: Tuple[str, ...] = ()
        # Active statement-level `IfStmt` predicates: list of (cond_var_name, cond_axes)
        self._stmt_conds: List[Tuple[str, Tuple[str, ...]]] = []

        # Pre-check which outputs need pre-allocation (static-slice, atomic, conditional, or multi-store)
        store_counts: Dict[str, int] = {p.name: 0 for p in self.prog.outputs}
        need_prealloc: Set[str] = set()

        def scan_stores(stmts: List[Stmt], par_vars: List[str], under_if: bool = False) -> None:
            for st in stmts:
                if isinstance(st, ParStmt):
                    scan_stores(st.body, par_vars + [st.var], under_if)
                elif isinstance(st, IfStmt):
                    scan_stores(st.then_body, par_vars, True)
                    scan_stores(st.else_body, par_vars, True)
                elif isinstance(st, WhileTileStmt):
                    scan_stores(st.body, par_vars, True)
                elif isinstance(st, StoreStmt):
                    store_counts[st.target] = store_counts.get(st.target, 0) + 1
                    if st.is_atomic or under_if:
                        need_prealloc.add(st.target)
                    else:
                        out_p = self.tp.output_map[st.target]
                        for ix in st.indices:
                            if not (isinstance(ix, VarRef) and ix.name in par_vars):
                                need_prealloc.add(st.target)
                                break
                        ix_names = [ix.name for ix in st.indices if isinstance(ix, VarRef)]
                        if len(set(ix_names)) != len(out_p.shape):
                            need_prealloc.add(st.target)

        scan_stores(self.prog.body, [], False)
        for oname, cnt in store_counts.items():
            if cnt != 1:
                need_prealloc.add(oname)
        self.prealloc_outs = need_prealloc

    def _fresh(self, prefix: str = "_t") -> str:
        name = f"{prefix}{self.tmp_cnt}"
        self.tmp_cnt += 1
        return name

    def _ensure_arange(self, var_name: str, bound: str) -> str:
        if var_name in self.chunk_slice:
            c0, c1 = self.chunk_slice[var_name]
            return f"torch.arange({c0}, {c1}, device=_dev, dtype=torch.int64)"
        if var_name not in self.emitted_aranges:
            self.emitted_aranges.add(var_name)
            self.arange_decls.append(f"    {var_name} = torch.arange({bound}, device=_dev, dtype=torch.int64)")
        return var_name

    def _align(self, code: str, src_axes: Tuple[str, ...], tgt_axes: Tuple[str, ...]) -> str:
        """Align a PyTorch tensor expression from `src_axes` to `tgt_axes` via permute/unsqueeze."""
        if not src_axes or src_axes == tgt_axes:
            return code
        pos_in_tgt = [tgt_axes.index(a) for a in src_axes]
        cur = code
        cur_axes = list(src_axes)
        if pos_in_tgt != sorted(pos_in_tgt):
            order = sorted(range(len(cur_axes)), key=lambda i: pos_in_tgt[i])
            perm_s = ", ".join(str(i) for i in order)
            cur = f"({cur}).permute({perm_s})"
            cur_axes = [cur_axes[i] for i in order]
        if tuple(cur_axes) == tgt_axes:
            return cur
        missing = [i for i, ax in enumerate(tgt_axes) if ax not in cur_axes]
        if len(missing) == 1:
            dim_arg = -1 if missing[0] == len(tgt_axes) - 1 else missing[0]
            return f"({cur}).unsqueeze({dim_arg})" if any(c in cur for c in " +-*/") else f"{cur}.unsqueeze({dim_arg})"
        slices = [":" if ax in cur_axes else "None" for ax in tgt_axes]
        base = f"({cur})" if any(c in cur for c in " +-*/") else cur
        return f"{base}[{', '.join(slices)}]"

    def _permute_to(self, code: str, src_axes: Tuple[str, ...], tgt_axes: Tuple[str, ...]) -> str:
        """Permute a tensor whose axes are a permutation of `tgt_axes` (zero-copy view)."""
        if src_axes == tgt_axes:
            return code
        if (
            len(src_axes) >= 2
            and src_axes[:-2] == tgt_axes[:-2]
            and src_axes[-2] == tgt_axes[-1]
            and src_axes[-1] == tgt_axes[-2]
        ):
            base = f"({code})" if any(c in code for c in " +-*/") else code
            return f"{base}.transpose(-1, -2)"
        order = [src_axes.index(ax) for ax in tgt_axes]
        return f"({code}).permute({', '.join(str(i) for i in order)})"

    def _to_tensor(self, code: str, axes: Tuple[str, ...], kind: str) -> str:
        if axes:
            return code
        self.needs_tensor_helpers = True
        dt = "torch.int64" if kind == "i32" else ("torch.bool" if kind == "bool" else "torch.float32")
        return f"_bean_to_tensor({code}, _dev, {dt})"

    def _union_axes(self, a: Tuple[str, ...], b: Tuple[str, ...], active: Tuple[str, ...]) -> Tuple[str, ...]:
        present = set(a) | set(b)
        out = [ax for ax in active if ax in present]
        for ax in a + b:
            if ax not in out:
                out.append(ax)
        return tuple(out)

    def _axis_shape_expr(self, axes: Tuple[str, ...]) -> Optional[str]:
        if not axes:
            return None
        dims_s: List[str] = []
        for ax in axes:
            if ax in self.chunk_slice:
                c0, c1 = self.chunk_slice[ax]
                dims_s.append(f"({c1} - {c0})")
            elif ax in self.var_dim:
                dims_s.append(self.var_dim[ax])
            else:
                return None
        return "(" + ", ".join(dims_s) + ("," if len(dims_s) == 1 else "") + ")"

    def _collect_grad_deps(self, e: Expr) -> Tuple[str, ...]:
        """Collect in-scope differentiable float variable names referenced in `e` so skipped
        lazy branches preserve zero-gradient autograd connectivity without executing."""
        found: List[str] = []
        seen: Set[str] = set()

        def _maybe_add(name: str, bound: Set[str]) -> None:
            if name in bound or name in seen:
                return
            if name in self.var_axes and self.var_kind.get(name) in ("f32", "vec", "mat", "view"):
                seen.add(name)
                found.append(name)
            elif name in self.tp.input_map and self.tp.input_map[name].dtype in ("f32", "f16", "bf16", "f8e4m3", "f8e5m2"):
                seen.add(name)
                found.append(name)

        def _walk(cur: Expr, bound: Set[str]) -> None:
            if isinstance(cur, VarRef):
                _maybe_add(cur.name, bound)
            elif isinstance(cur, (IndexExpr, GatherExpr, PermuteExpr)):
                _maybe_add(cur.tensor, bound)
            elif isinstance(cur, UnaryOp):
                if cur.op in ("stop_grad", "i32", "bit_not", "!", "isfinite", "isnan", "isinf", "floor", "ceil", "round", "trunc"):
                    return
                _walk(cur.arg, bound)
            elif isinstance(cur, BinOp):
                if cur.op in ("==", "!=", "<", "<=", ">", ">=", "&&", "||", "floordiv", "mod", "bit_and", "bit_or", "bit_xor", "shl", "shr"):
                    return
                if cur.op == "straight_through":
                    _walk(cur.rhs, bound)
                    return
                _walk(cur.lhs, bound)
                _walk(cur.rhs, bound)
            elif isinstance(cur, MaskExpr):
                _walk(cur.true_val, bound)
                _walk(cur.false_val, bound)
            elif isinstance(cur, ClampExpr):
                _walk(cur.expr, bound)
                _walk(cur.lo, bound)
                _walk(cur.hi, bound)
            elif isinstance(cur, LetExpr):
                cur_b = set(bound)
                for st in cur.stmts:
                    _walk(st.rhs, cur_b)
                    cur_b.update(st.targets)
                _walk(cur.result, cur_b)
            elif isinstance(cur, (ContractExpr, OuterExpr)):
                _walk(cur.lhs, bound)
                _walk(cur.rhs, bound)
            elif isinstance(cur, SortExpr):
                if not cur.op.startswith("argsort"):
                    _walk(cur.expr, bound)
            elif isinstance(cur, TupleExpr):
                for el in cur.elems:
                    _walk(el, bound)

        _walk(e, set())
        return tuple(found)

    @staticmethod
    def _fmt_deps_tuple(deps: Tuple[str, ...]) -> str:
        if not deps:
            return "()"
        if len(deps) == 1:
            return f"({deps[0]},)"
        return "(" + ", ".join(deps) + ")"

    def _emit_index_expr(self, e: IndexExpr, active: Tuple[str, ...]) -> Tuple[str, Tuple[str, ...], str]:
        # Case 1: Indexing a local vector-valued variable (`vec:D` or `ivec:D`)
        if e.tensor in self.var_kind and (
            self.var_kind[e.tensor] in ("vec", "ivec")
            or self.var_kind[e.tensor].startswith("vec:")
            or self.var_kind[e.tensor].startswith("ivec:")
        ):
            base_axes = self.var_axes[e.tensor]
            out_k = "i32" if self.var_kind[e.tensor].startswith("ivec") else "f32"
            ix0 = e.indices[0]
            if isinstance(ix0, VarRef) and ix0.name in active:
                new_axes = base_axes[:-1] + (ix0.name,)
                return (e.tensor, new_axes, out_k)
            if isinstance(ix0, NumLit):
                return (f"{e.tensor}[..., {int(ix0.value)}]", base_axes[:-1], out_k)
            ic, ia, _ = self._emit_expr(ix0, active)  # type: ignore[arg-type]
            return (f"{e.tensor}[..., ({ic}).long()]", self._union_axes(base_axes[:-1], ia, active), out_k)
        # Case 1b: Indexing a local outer-product matrix (`mat`)
        if e.tensor in self.var_kind and self.var_kind[e.tensor] == "mat":
            base_axes = self.var_axes[e.tensor][:-2]
            ix0, ix1 = e.indices[0], e.indices[1]
            if isinstance(ix0, VarRef) and ix0.name in active and isinstance(ix1, VarRef) and ix1.name in active:
                return (e.tensor, base_axes + (ix0.name, ix1.name), "f32")
            c0, a0, _ = self._emit_expr(ix0, active)  # type: ignore[arg-type]
            c1, a1, _ = self._emit_expr(ix1, active)  # type: ignore[arg-type]
            return (f"{e.tensor}[..., ({c0}).long(), ({c1}).long()]", self._union_axes(base_axes, self._union_axes(a0, a1, active), active), "f32")
        # Case 1c: Indexing a permuted tensor view (`view`)
        if e.tensor in self.var_kind and self.var_kind[e.tensor] == "view":
            base = e.tensor
            kind = "f32"
            param = None
        else:
            param = self.tp.input_map[e.tensor]
            if param.dtype == "f8e4m3":
                base = f"({e.tensor}.view(torch.float8_e4m3fn).float() if {e.tensor}.dtype == torch.uint8 else {e.tensor}.float())"
            elif param.dtype == "f8e5m2":
                base = f"({e.tensor}.view(torch.float8_e5m2).float() if {e.tensor}.dtype == torch.uint8 else {e.tensor}.float())"
            elif param.dtype in ("f16", "bf16", "f32"):
                base = f"{e.tensor}.float()"
            elif param.dtype == "u32":
                base = f"({e.tensor}.to(torch.int64) & 0xFFFFFFFF)"
            else:
                base = f"{e.tensor}.to(torch.int64)"
            kind = "i32" if param.dtype in ("i32", "u32", "i8", "u8", "i4x2", "f4e2m1x2") else "f32"

        # Fast path: all indices are distinct active loop variables, static ints, or trailing `:` slice
        simple_axes: List[str] = []
        slice_parts: List[str] = []
        all_simple = True
        needs_slice = False
        seen_vars: Set[str] = set()
        for ix in e.indices:
            if ix is None:
                slice_parts.append(":")
                simple_axes.append("__slice__")
            elif isinstance(ix, VarRef) and ix.name in active and ix.name not in seen_vars:
                seen_vars.add(ix.name)
                if ix.name in self.chunk_slice:
                    c0, c1 = self.chunk_slice[ix.name]
                    slice_parts.append(f"{c0}:{c1}")
                    needs_slice = True
                else:
                    slice_parts.append(":")
                simple_axes.append(ix.name)
            elif isinstance(ix, NumLit):
                needs_slice = True
                slice_parts.append(str(int(ix.value)))
            else:
                all_simple = False
                break

        if all_simple:
            if not needs_slice:
                return (base, tuple(simple_axes), kind)
            return (f"{base}[{', '.join(slice_parts)}]", tuple(simple_axes), kind)

        # General fancy indexing (e.g., repeated loop var `X[t, t]` or dynamic tensor index,
        # supporting `:` slice at ANY axis via zero-copy `.movedim(slice_pos, -1)`!)
        idx_codes: List[Tuple[str, Tuple[str, ...]]] = []
        union_ax: Tuple[str, ...] = ()
        slice_axes = [i for i, ix in enumerate(e.indices) if ix is None]
        has_slice = len(slice_axes) == 1
        slice_pos = slice_axes[0] if has_slice else -1
        eff_indices = [ix for ix in e.indices if ix is not None]
        for ix in eff_indices:
            ic, ia, _ = self._emit_expr(ix, active)
            idx_codes.append((ic, ia))
            union_ax = self._union_axes(union_ax, ia, active)
        aligned_idxs = []
        for ic, ia in idx_codes:
            al = self._align(ic, ia, union_ax)
            aligned_idxs.append(f"({al}).long()" if ia else f"int({al})")
        base_eff = base
        if has_slice and slice_pos != len(e.indices) - 1:
            base_eff = f"({base}).movedim({slice_pos}, -1)"
        if has_slice:
            aligned_idxs.append(":")
            out_axes = union_ax + ("__slice__",)
        else:
            out_axes = union_ax
        return (f"{base_eff}[{', '.join(aligned_idxs)}]", out_axes, kind)

    def _emit_contract_pair(
        self,
        lc: str,
        la: Tuple[str, ...],
        rc: str,
        ra: Tuple[str, ...],
        red_axis: str,
        order_hint: Tuple[str, ...],
        fold_len_expr: str = "1",
    ) -> Tuple[str, Tuple[str, ...]]:
        """Generic tensor contraction `sum_{red_axis} (L * R)` -> `torch.matmul` or `torch.einsum`.

        Eliminates broadcast-multiply-reduce intermediates (`[N, M, D]`, `[BT, V, D]`, etc.)
        wherever mathematically valid, and pulls reduction-invariant factors outside the sum.
        """
        l_has = red_axis in la
        r_has = red_axis in ra

        # Case 1: Both independent of reduction axis -> scale product by fold length
        if not l_has and not r_has:
            u = self._union_axes(la, ra, order_hint)
            la_al = self._align(lc, la, u)
            ra_al = self._align(rc, ra, u)
            return (f"(({la_al} * {ra_al}) * float({fold_len_expr}))", u)

        # Case 2: Only RHS depends on reduction axis -> pull LHS outside sum
        if not l_has and r_has:
            r_dim = ra.index(red_axis)
            r_red = f"({rc}).sum(dim={r_dim})"
            r_rem = tuple(ax for ax in ra if ax != red_axis)
            u = self._union_axes(la, r_rem, order_hint)
            la_al = self._align(lc, la, u)
            ra_al = self._align(r_red, r_rem, u)
            return (f"({la_al} * {ra_al})", u)

        # Case 3: Only LHS depends on reduction axis -> pull RHS outside sum
        if l_has and not r_has:
            l_dim = la.index(red_axis)
            l_red = f"({lc}).sum(dim={l_dim})"
            l_rem = tuple(ax for ax in la if ax != red_axis)
            u = self._union_axes(l_rem, ra, order_hint)
            la_al = self._align(l_red, l_rem, u)
            ra_al = self._align(rc, ra, u)
            return (f"({la_al} * {ra_al})", u)

        # Case 4: True contraction (`red_axis in la` AND `red_axis in ra`)!
        batch = [ax for ax in order_hint if ax != red_axis and ax in la and ax in ra]
        for ax in la:
            if ax != red_axis and ax in ra and ax not in batch:
                batch.append(ax)
        l_free = [ax for ax in la if ax != red_axis and ax not in batch]
        r_free = [ax for ax in ra if ax != red_axis and ax not in batch]

        # Clean `torch.matmul` fast path (0D/1D/2D/batched matmul: zero 3D broadcast intermediate!)
        if len(l_free) <= 1 and len(r_free) <= 1 and (len(l_free) + len(r_free) >= 1):
            l_tgt = tuple(batch + l_free + [red_axis])
            r_tgt = tuple(batch + [red_axis] + r_free)
            l_ord = self._permute_to(lc, la, l_tgt)
            r_ord = self._permute_to(rc, ra, r_tgt)
            out_ax = tuple(batch + l_free + r_free)
            if batch and not l_free:
                return (f"torch.matmul(({l_ord}).unsqueeze(-2), {r_ord}).squeeze(-2)", out_ax)
            if batch and not r_free:
                return (f"torch.matmul({l_ord}, ({r_ord}).unsqueeze(-1)).squeeze(-1)", out_ax)
            return (f"torch.matmul({l_ord}, {r_ord})", out_ax)

        # General `torch.einsum` contraction (also zero broadcast intermediate!)
        out_list: List[str] = []
        for ax in order_hint:
            if ax != red_axis and (ax in la or ax in ra) and ax not in out_list:
                out_list.append(ax)
        for ax in la + ra:
            if ax != red_axis and ax not in out_list:
                out_list.append(ax)
        letters = "abcdefghijlmnopqrstuvwxyz"
        ax_ch = {red_axis: "k"}
        li = 0
        for ax in out_list:
            ax_ch[ax] = letters[li]
            li += 1
        sub_l = "".join(ax_ch[ax] for ax in la)
        sub_r = "".join(ax_ch[ax] for ax in ra)
        sub_o = "".join(ax_ch[ax] for ax in out_list)
        return (f'torch.einsum("{sub_l},{sub_r}->{sub_o}", {lc}, {rc})', tuple(out_list))

    def _emit_contract(self, e: ContractExpr, active: Tuple[str, ...]) -> Tuple[str, Tuple[str, ...], str]:
        ci = self.tp.contracts.get(e.node_id)
        if ci is not None and (ci.is_sp24 or ci.has_operand_view or ci.has_sub_k or ci.has_k_gather):
            raise BeanCompileError(
                f"PyTorch backend does not support v0.5.2 sparse/view/sub-K/k_gather contraction "
                f"on node {e.node_id!r}; use CUDA/CPU backend."
            )
        if not isinstance(e.lhs, IndexExpr) or not isinstance(e.rhs, IndexExpr):
            raise BeanCompileError(
                f"PyTorch backend does not support v0.5.2 contraction operand view on node {e.node_id!r}; "
                f"use CUDA/CPU backend."
            )
        lc, la, lk = self._emit_index_expr(e.lhs, active)
        rc, ra, rk = self._emit_index_expr(e.rhs, active)
        if lk != "f32":
            lc = f"({lc}).float()"
        if rk != "f32":
            rc = f"({rc}).float()"
        assert "__slice__" in la and "__slice__" in ra
        code, out_ax = self._emit_contract_pair(lc, la, rc, ra, "__slice__", active)
        return (code, out_ax, "f32")

    def _emit_expr(self, e: Expr, active: Tuple[str, ...]) -> Tuple[str, Tuple[str, ...], str]:
        if isinstance(e, NumLit):
            return (repr(float(e.value)), (), "f32")
        if isinstance(e, VarRef):
            if e.name in self.var_dim:
                arr = self._ensure_arange(e.name, self.var_dim[e.name])
                return (arr, (e.name,), "i32")
            if e.name in self.var_axes:
                return (e.name, self.var_axes[e.name], self.var_kind[e.name])
            if e.name in self.tp.dims:
                return (e.name, (), "i32")
            if e.name in self.tp.input_map:
                p = self.tp.input_map[e.name]
                if not p.shape:
                    return (e.name, (), p.dtype)
                return (f"{e.name}.float()", (), "f32")
            return (e.name, (), "f32")
        if isinstance(e, IndexExpr):
            return self._emit_index_expr(e, active)
        if isinstance(e, SafeIdxExpr):
            ec, ea, _ = self._emit_expr(e.expr, active)
            if e.op == "clamp_idx":
                if ea:
                    return (f"torch.clamp(({ec}).to(torch.int64), 0, max(0, {e.bound_dim} - 1))", ea, "i32")
                return (f"max(0, min(int({ec}), {e.bound_dim} - 1))", (), "i32")
            if e.op == "wrap_idx":
                if ea:
                    return (f"torch.remainder(({ec}).to(torch.int64), {e.bound_dim})", ea, "i32")
                return (f"(int({ec}) % {e.bound_dim})", (), "i32")
            raise BeanCompileError(f"PyTorch emitter unsupported SafeIdxExpr {e.op!r}")
        if isinstance(e, ContractExpr):
            return self._emit_contract(e, active)
        if isinstance(e, UnaryOp):
            ac, aa, ak = self._emit_expr(e.arg, active)
            if e.op == "lift_lse":
                return (ac, aa, "f32")
            if e.op == "stop_grad":
                return (f"({ac}).detach()" if aa else ac, aa, ak)
            if e.op == "-":
                return (f"(-{ac})", aa, ak)
            if e.op == "!":
                return (f"(~{ac})" if aa else f"(not {ac})", aa, "bool")
            if e.op == "bit_not":
                return (f"(~({ac}).to(torch.int32))" if aa else f"(~int({ac}))", aa, "i32")
            if e.op == "f32":
                return (f"({ac}).float()" if aa else f"float({ac})", aa, "f32")
            if e.op == "i32":
                return (f"({ac}).to(torch.int32)" if aa else f"int({ac})", aa, "i32")
            if e.op == "u32":
                self.needs_tensor_helpers = True
                return (f"_bean_u32({ac})", aa, "i32")
            if e.op == "popc":
                self.needs_tensor_helpers = True
                return (f"_bean_popc_u32({ac})", aa, "i32")
            if e.op == "f16":
                t = self._to_tensor(ac, aa, ak)
                return (f"({t}).to(torch.float16).float()", aa, "f32")
            if e.op == "bf16":
                t = self._to_tensor(ac, aa, ak)
                return (f"({t}).to(torch.bfloat16).float()", aa, "f32")
            if e.op == "f8e4m3":
                t = self._to_tensor(ac, aa, ak)
                return (f"torch.clamp(({t}).float(), -448.0, 448.0).to(torch.float8_e4m3fn).float()", aa, "f32")
            if e.op == "f8e5m2":
                t = self._to_tensor(ac, aa, ak)
                return (f"torch.clamp(({t}).float(), -57344.0, 57344.0).to(torch.float8_e5m2).float()", aa, "f32")
            if e.op == "i8":
                self.needs_tensor_helpers = True
                t = self._to_tensor(ac, aa, ak)
                return (f"torch.clamp(_bean_round(torch.where(torch.isnan(({t}).float()), 0.0, ({t}).float())), -128.0, 127.0).to(torch.int32)", aa, "i32")
            if e.op == "u8":
                self.needs_tensor_helpers = True
                t = self._to_tensor(ac, aa, ak)
                return (f"torch.clamp(_bean_round(torch.where(torch.isnan(({t}).float()), 0.0, ({t}).float())), 0.0, 255.0).to(torch.int32)", aa, "i32")
            if e.op == "e8m0_scale":
                self.needs_tensor_helpers = True
                if self._guard_var is not None:
                    eff_ax = self._union_axes(self._guard_axes, aa, active)
                    a_al = self._align(ac, aa, eff_ax)
                    m_al = self._align(self._guard_var, self._guard_axes, eff_ax)
                    return (f"_bean_e8m0_scale({a_al}, {m_al})", eff_ax, "f32")
                t = self._to_tensor(ac, aa, ak)
                return (f"_bean_e8m0_scale({t})", aa, "f32")
            if e.op == "unpack_i4_lo":
                t = self._to_tensor(ac, aa, ak)
                return (f"(((({t}).to(torch.int32) & 0xF) ^ 8) - 8)", aa, "i32")
            if e.op == "unpack_i4_hi":
                t = self._to_tensor(ac, aa, ak)
                return (f"((((({t}).to(torch.int32) >> 4) & 0xF) ^ 8) - 8)", aa, "i32")
            if e.op == "unpack_f4_lo":
                self.needs_tensor_helpers = True
                t = self._to_tensor(ac, aa, ak)
                return (f"_bean_decode_e2m1(({t}).to(torch.int64) & 0xF)", aa, "f32")
            if e.op == "unpack_f4_hi":
                self.needs_tensor_helpers = True
                t = self._to_tensor(ac, aa, ak)
                return (f"_bean_decode_e2m1((({t}).to(torch.int64) >> 4) & 0xF)", aa, "f32")
            if e.op == "f4e2m1":
                self.needs_tensor_helpers = True
                t = self._to_tensor(ac, aa, ak)
                return (f"_bean_f4e2m1({t})", aa, "f32")
            if e.op in ("isfinite", "isnan", "isinf"):
                t = self._to_tensor(ac, aa, ak) if not aa else ac
                return (f"torch.{e.op}({t})", aa, "bool")
            if e.op == "round":
                self.needs_tensor_helpers = True
                t = self._to_tensor(ac, aa, ak) if aa else ac
                return (f"_bean_round({t})", aa, "f32")
            fn_map = {
                "exp": "torch.exp", "expm1": "torch.expm1",
                "log": "torch.log", "log1p": "torch.log1p",
                "sqrt": "torch.sqrt", "rsqrt": "torch.rsqrt",
                "tanh": "torch.tanh", "sigmoid": "torch.sigmoid",
                "softplus": "torch.nn.functional.softplus",
                "logsigmoid": "torch.nn.functional.logsigmoid",
                "abs": "torch.abs", "sin": "torch.sin", "cos": "torch.cos", "erf": "torch.erf",
                "floor": "torch.floor", "ceil": "torch.ceil",
                "trunc": "torch.trunc",
            }
            if e.op in fn_map:
                _safe_unary_vals = {
                    "log": 1.0, "sqrt": 1.0, "rsqrt": 1.0,
                    "log1p": 0.0, "exp": 0.0, "expm1": 0.0,
                }
                if self._guard_var is not None and e.op in _safe_unary_vals:
                    self.needs_tensor_helpers = True
                    eff_ax = self._union_axes(self._guard_axes, aa, active)
                    a_al = self._align(ac, aa, eff_ax)
                    m_al = self._align(self._guard_var, self._guard_axes, eff_ax)
                    sv = _safe_unary_vals[e.op]
                    return (f"{fn_map[e.op]}(_bean_safe_arg({a_al}, {m_al}, {sv}))", eff_ax, "f32")
                t = self._to_tensor(ac, aa, ak) if not aa else ac
                return (f"{fn_map[e.op]}({t})", aa, "f32")
            raise BeanCompileError(f"PyTorch emitter unsupported unary op {e.op!r}")
        if isinstance(e, BitOpExpr):
            self.needs_tensor_helpers = True
            emitted_args = [self._emit_expr(a, active) for a in e.args]
            out_ax: Tuple[str, ...] = ()
            for _, aa, _ in emitted_args:
                out_ax = self._union_axes(out_ax, aa, active)
            aligned_args = [self._align(ac, aa, out_ax) for ac, aa, _ in emitted_args]
            if e.op == "bfe":
                return (f"_bean_bfe_u32({aligned_args[0]}, {aligned_args[1]}, {aligned_args[2]})", out_ax, "i32")
            if e.op == "bfi":
                return (f"_bean_bfi_u32({aligned_args[0]}, {aligned_args[1]}, {aligned_args[2]}, {aligned_args[3]})", out_ax, "i32")
            if e.op == "fshl":
                return (f"_bean_fshl_u32({aligned_args[0]}, {aligned_args[1]}, {aligned_args[2]})", out_ax, "i32")
            if e.op == "fshr":
                return (f"_bean_fshr_u32({aligned_args[0]}, {aligned_args[1]}, {aligned_args[2]})", out_ax, "i32")
            if e.op == "warp_lut":
                val_k = emitted_args[0][2]
                if not active:
                    return (aligned_args[0], out_ax, val_k)
                inner_ax = active[-1]
                # Intersect any enclosing dynamic statement masks (WhileTileStmt / IfStmt)
                act_expr: Optional[str] = None
                act_ax: Tuple[str, ...] = ()
                for mc, ma in self._stmt_conds:
                    if not ma:
                        continue
                    act_ax = self._union_axes(act_ax, ma, active)
                if act_ax:
                    parts_m = [f"({self._align(mc, ma, act_ax)}).bool()" for mc, ma in self._stmt_conds if ma]
                    act_expr = " & ".join(parts_m)
                eff_ax = self._union_axes(out_ax, act_ax, active) if act_expr is not None else out_ax
                if inner_ax not in eff_ax:
                    # Value & mask are uniform along innermost par axis -> warp_lut is identity on val
                    return (aligned_args[0], out_ax, val_k)
                v_al = self._align(emitted_args[0][0], emitted_args[0][1], eff_ax)
                l_al = self._align(emitted_args[1][0], emitted_args[1][1], eff_ax)
                if act_expr is not None:
                    m_al = self._align(f"({act_expr})", act_ax, eff_ax)
                    return (f"_bean_warp_lut({v_al}, {l_al}, {m_al})", eff_ax, val_k)
                return (f"_bean_warp_lut({v_al}, {l_al})", eff_ax, val_k)
            raise BeanCompileError(f"PyTorch emitter unsupported BitOpExpr {e.op!r}")
        if isinstance(e, ClampExpr):
            xc, xa, xk = self._emit_expr(e.expr, active)
            lc, la, lk = self._emit_expr(e.lo, active)
            hc, ha, hk = self._emit_expr(e.hi, active)
            out_ax = self._union_axes(self._union_axes(xa, la, active), ha, active)
            xt = self._to_tensor(self._align(xc, xa, out_ax), out_ax if xa else (), xk)
            lt = self._to_tensor(self._align(lc, la, out_ax), out_ax if la else (), lk)
            ht = self._to_tensor(self._align(hc, ha, out_ax), out_ax if ha else (), hk)
            return (f"torch.minimum(torch.maximum({xt}, {lt}), {ht})", out_ax, "f32")
        if isinstance(e, OuterExpr):
            uc, ua, _ = self._emit_expr(e.lhs, active)
            vc, va, _ = self._emit_expr(e.rhs, active)
            outer_a = self._union_axes(ua[:-1], va[:-1], active)
            ua_al = self._align(uc, ua, outer_a + ("__slice__",))
            va_al = self._align(vc, va, outer_a + ("__slice__",))
            return (f"({ua_al}.unsqueeze(-1) * {va_al}.unsqueeze(-2))", outer_a + ("__mat0__", "__mat1__"), "mat")
        if isinstance(e, PermuteExpr):
            p_str = ", ".join(str(a) for a in e.perm)
            return (f"{e.tensor}.float().permute({p_str})", (), "view")
        if isinstance(e, SortExpr):
            vc, va, _ = self._emit_expr(e.expr, active)
            desc = "True" if e.op.endswith("_desc") else "False"
            if e.op.startswith("argsort"):
                return (f"torch.argsort({vc}, dim=-1, descending={desc}, stable=True).to(torch.int32)", va, "ivec")
            return (f"torch.sort({vc}, dim=-1, descending={desc}, stable=True).values", va, "vec")
        if isinstance(e, BinOp):
            if e.op == "scale":
                sc, sa, _ = self._emit_expr(e.lhs, active)
                vc, va, _ = self._emit_expr(e.rhs, active)
                outer_a = self._union_axes(sa, va[:-1], active)
                sa_al = self._align(sc, sa, outer_a)
                va_al = self._align(vc, va, outer_a + ("__slice__",))
                sa_term = f"({sa_al}).unsqueeze(-1)" if outer_a else sa_al
                return (f"({sa_term} * {va_al})", outer_a + ("__slice__",), "vec")
            if e.op in ("&&", "||"):
                if _expr_may_fault(e.rhs):
                    self.needs_tensor_helpers = True
                    outer_g, outer_ga = self._guard_var, self._guard_axes
                    lc, la, lk = self._emit_expr(e.lhs, active)
                    if not la and outer_g is None:
                        rc, ra, rk = self._emit_expr(e.rhs, active)
                        if not ra:
                            op_py = "and" if e.op == "&&" else "or"
                            return (f"(({lc}) {op_py} ({rc}))", (), "bool")
                        sh_s = self._axis_shape_expr(ra) or "None"
                        fn_s = "_bean_and" if e.op == "&&" else "_bean_or"
                        m_var = self._fresh("_m")
                        return (f"{fn_s}({lc}, lambda {m_var}: {rc}, _dev, None, {sh_s}, None)", ra, "bool")
                    m_var = self._fresh("_m")
                    rhs_ga = self._union_axes(outer_ga, la, active)
                    self._guard_var, self._guard_axes = m_var, rhs_ga
                    try:
                        rc, ra, rk = self._emit_expr(e.rhs, active)
                    finally:
                        self._guard_var, self._guard_axes = outer_g, outer_ga
                    out_ax = self._union_axes(la, ra, active)
                    lc_c = self._align(lc, la, rhs_ga)
                    om_c = self._align(outer_g, outer_ga, rhs_ga) if outer_g is not None else "None"
                    rc_out = self._align(rc, ra, out_ax)
                    sh_s = self._axis_shape_expr(out_ax) or "None"
                    l_al_s = f"lambda _l: {self._align('_l', rhs_ga, out_ax)}" if (rhs_ga and rhs_ga != out_ax) else "None"
                    fn_s = "_bean_and" if e.op == "&&" else "_bean_or"
                    return (f"{fn_s}({lc_c}, lambda {m_var}: {rc_out}, _dev, {om_c}, {sh_s}, {l_al_s})", out_ax, "bool")
                lc, la, lk = self._emit_expr(e.lhs, active)
                rc, ra, rk = self._emit_expr(e.rhs, active)
                out_ax = self._union_axes(la, ra, active)
                la_al = self._align(lc, la, out_ax)
                ra_al = self._align(rc, ra, out_ax)
                if not out_ax:
                    op_py = "and" if e.op == "&&" else "or"
                    return (f"(({la_al}) {op_py} ({ra_al}))", (), "bool")
                op_s = "&" if e.op == "&&" else "|"
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"({lt} {op_s} {rt})", out_ax, "bool")
            lc, la, lk = self._emit_expr(e.lhs, active)
            rc, ra, rk = self._emit_expr(e.rhs, active)
            out_ax = self._union_axes(la, ra, active)
            la_al = self._align(lc, la, out_ax)
            ra_al = self._align(rc, ra, out_ax)
            if e.op in ("max", "min"):
                fn = "torch.maximum" if e.op == "max" else "torch.minimum"
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"{fn}({lt}, {rt})", out_ax, "f32")
            if e.op == "pow":
                if self._guard_var is not None:
                    self.needs_tensor_helpers = True
                    eff_ax = self._union_axes(self._guard_axes, out_ax, active)
                    la_e = self._align(lc, la, eff_ax)
                    ra_e = self._align(rc, ra, eff_ax)
                    m_e = self._align(self._guard_var, self._guard_axes, eff_ax)
                    return (f"torch.pow(_bean_safe_arg({la_e}, {m_e}, 1.0), _bean_safe_arg({ra_e}, {m_e}, 1.0))", eff_ax, "f32")
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"torch.pow({lt}, {rt})", out_ax, "f32")
            if e.op == "quant_i8":
                self.needs_tensor_helpers = True
                if self._guard_var is not None:
                    eff_ax = self._union_axes(self._guard_axes, out_ax, active)
                    la_e = self._align(lc, la, eff_ax)
                    ra_e = self._align(rc, ra, eff_ax)
                    m_e = self._align(self._guard_var, self._guard_axes, eff_ax)
                    return (f"_bean_quant_i8({la_e}, {ra_e}, {m_e})", eff_ax, "f32")
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"_bean_quant_i8({lt}, {rt})", out_ax, "f32")
            if e.op == "quant_f8e4m3":
                self.needs_tensor_helpers = True
                if self._guard_var is not None:
                    eff_ax = self._union_axes(self._guard_axes, out_ax, active)
                    la_e = self._align(lc, la, eff_ax)
                    ra_e = self._align(rc, ra, eff_ax)
                    m_e = self._align(self._guard_var, self._guard_axes, eff_ax)
                    return (f"_bean_quant_f8e4m3({la_e}, {ra_e}, {m_e})", eff_ax, "f32")
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"_bean_quant_f8e4m3({lt}, {rt})", out_ax, "f32")
            if e.op == "quant_f8e5m2":
                self.needs_tensor_helpers = True
                if self._guard_var is not None:
                    eff_ax = self._union_axes(self._guard_axes, out_ax, active)
                    la_e = self._align(lc, la, eff_ax)
                    ra_e = self._align(rc, ra, eff_ax)
                    m_e = self._align(self._guard_var, self._guard_axes, eff_ax)
                    return (f"_bean_quant_f8e5m2({la_e}, {ra_e}, {m_e})", eff_ax, "f32")
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"_bean_quant_f8e5m2({lt}, {rt})", out_ax, "f32")
            if e.op == "dequant":
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"(({lt}).float() * ({rt}).float())", out_ax, "f32")
            if e.op == "pack_i4x2":
                self.needs_tensor_helpers = True
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"((torch.clamp(_bean_round(torch.where(torch.isnan(({lt}).float()), 0.0, ({lt}).float())), -8.0, 7.0).to(torch.int32) & 0xF) | ((torch.clamp(_bean_round(torch.where(torch.isnan(({rt}).float()), 0.0, ({rt}).float())), -8.0, 7.0).to(torch.int32) & 0xF) << 4))", out_ax, "i32")
            if e.op == "pack_f4e2m1x2":
                self.needs_tensor_helpers = True
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"_bean_pack_f4e2m1x2({lt}, {rt})", out_ax, "i32")
            if e.op == "quant_f4e2m1":
                self.needs_tensor_helpers = True
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"_bean_quant_f4e2m1({lt}, {rt})", out_ax, "f32")
            if e.op == "dequant_mxfp4":
                self.needs_tensor_helpers = True
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"(({lt}).float() * _bean_e8m0_scale({rt}))", out_ax, "f32")
            if e.op == "dequant_nvfp4":
                self.needs_tensor_helpers = True
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"(({lt}).float() * torch.clamp(({rt}).float(), -448.0, 448.0).to(torch.float8_e4m3fn).float())", out_ax, "f32")
            if e.op == "straight_through":
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"({rt} + ({lt} - {rt}).detach())", out_ax, "f32")
            if e.op in ("bit_and", "bit_or", "bit_xor", "shl", "shr"):
                bmap = {"bit_and": "&", "bit_or": "|", "bit_xor": "^", "shl": "<<", "shr": ">>"}
                if out_ax:
                    lt = self._to_tensor(la_al, out_ax if la else (), lk)
                    rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                    if e.op in ("shl", "shr"):
                        return (f"(({lt}).to(torch.int32) {bmap[e.op]} (({rt}).to(torch.int32) & 31))", out_ax, "i32")
                    return (f"(({lt}).to(torch.int32) {bmap[e.op]} ({rt}).to(torch.int32))", out_ax, "i32")
                if e.op in ("shl", "shr"):
                    return (f"(int({la_al}) {bmap[e.op]} (int({ra_al}) & 31))", (), "i32")
                return (f"(int({la_al}) {bmap[e.op]} int({ra_al}))", (), "i32")
            if e.op == "floordiv":
                if self._guard_var is not None:
                    self.needs_tensor_helpers = True
                    eff_ax = self._union_axes(self._guard_axes, out_ax, active)
                    la_e = self._align(lc, la, eff_ax)
                    ra_e = self._align(rc, ra, eff_ax)
                    m_e = self._align(self._guard_var, self._guard_axes, eff_ax)
                    return (f"_bean_floordiv_t({la_e}, {ra_e}, {m_e})", eff_ax, "i32")
                if out_ax:
                    self.needs_tensor_helpers = True
                    lt = self._to_tensor(la_al, out_ax if la else (), lk)
                    rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                    return (f"_bean_floordiv_t(({lt}).to(torch.int64), ({rt}).to(torch.int64))", out_ax, "i32")
                return (f"(int({la_al}) // int({ra_al}))", (), "i32")
            if e.op == "mod":
                if self._guard_var is not None:
                    self.needs_tensor_helpers = True
                    eff_ax = self._union_axes(self._guard_axes, out_ax, active)
                    la_e = self._align(lc, la, eff_ax)
                    ra_e = self._align(rc, ra, eff_ax)
                    m_e = self._align(self._guard_var, self._guard_axes, eff_ax)
                    return (f"_bean_mod_t({la_e}, {ra_e}, {m_e})", eff_ax, "i32")
                if out_ax:
                    self.needs_tensor_helpers = True
                    lt = self._to_tensor(la_al, out_ax if la else (), lk)
                    rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                    return (f"_bean_mod_t(({lt}).to(torch.int64), ({rt}).to(torch.int64))", out_ax, "i32")
                return (f"(int({la_al}) % int({ra_al}))", (), "i32")
            if e.op == "/" and self._guard_var is not None:
                self.needs_tensor_helpers = True
                eff_ax = self._union_axes(self._guard_axes, out_ax, active)
                la_e = self._align(lc, la, eff_ax)
                ra_e = self._align(rc, ra, eff_ax)
                m_e = self._align(self._guard_var, self._guard_axes, eff_ax)
                return (f"_bean_div_t({la_e}, {ra_e}, {m_e})", eff_ax, "f32")
            if e.op in ("==", "!=", "<", "<=", ">", ">="):
                # Preserve exact integer comparison when comparing an integer expr with an exact int literal
                if lk == "i32" and isinstance(e.rhs, NumLit) and e.rhs.value == int(e.rhs.value):
                    ra_al = str(int(e.rhs.value))
                elif rk == "i32" and isinstance(e.lhs, NumLit) and e.lhs.value == int(e.lhs.value):
                    la_al = str(int(e.lhs.value))
                return (f"({la_al} {e.op} {ra_al})", out_ax, "bool")
            return (f"({la_al} {e.op} {ra_al})", out_ax, "f32")
        if isinstance(e, GatherExpr):
            return self._emit_expr(IndexExpr(e.tensor, list(e.indices)), active)
        if isinstance(e, MaskExpr):
            outer_g, outer_ga = self._guard_var, self._guard_axes
            cc, ca, ck = self._emit_expr(e.cond, active)
            may_fault = _expr_may_fault(e.true_val) or _expr_may_fault(e.false_val)
            # Fast-path for pure (non-faulting) tensor masks (zero host-device sync overhead on hot attention/FLCE paths)
            if not may_fault and ca:
                tc, ta, tk = self._emit_expr(e.true_val, active)
                fc, fa, fk = self._emit_expr(e.false_val, active)
                out_ax = self._union_axes(self._union_axes(ca, ta, active), fa, active)
                out_kind = (
                    "vec" if (tk == "vec" or fk == "vec")
                    else ("bool" if (tk == "bool" and fk == "bool")
                          else ("i32" if (tk == "i32" and fk == "i32") else "f32"))
                )
                ca_al = self._to_tensor(self._align(cc, ca, out_ax), out_ax if ca else (), ck)
                ta_al = self._to_tensor(self._align(tc, ta, out_ax), out_ax if ta else (), tk)
                fa_al = self._to_tensor(self._align(fc, fa, out_ax), out_ax if fa else (), fk)
                return (f"torch.where({ca_al}, {ta_al}, {fa_al})", out_ax, out_kind)
            # Lazy scalar-cond path when unguarded: untaken branch is never evaluated!
            t_deps = self._collect_grad_deps(e.true_val)
            f_deps = self._collect_grad_deps(e.false_val)
            t_deps_s = self._fmt_deps_tuple(t_deps)
            f_deps_s = self._fmt_deps_tuple(f_deps)
            if not ca and outer_g is None:
                tc, ta, tk = self._emit_expr(e.true_val, active)
                fc, fa, fk = self._emit_expr(e.false_val, active)
                out_ax = self._union_axes(ta, fa, active)
                out_kind = (
                    "vec" if (tk == "vec" or fk == "vec")
                    else ("bool" if (tk == "bool" and fk == "bool")
                          else ("i32" if (tk == "i32" and fk == "i32") else "f32"))
                )
                if not out_ax and not t_deps and not f_deps:
                    return (f"(({tc}) if ({cc}) else ({fc}))", (), out_kind)
                self.needs_tensor_helpers = True
                out_dt = "torch.int64" if out_kind == "i32" else ("torch.bool" if out_kind == "bool" else "torch.float32")
                tc_out = self._align(tc, ta, out_ax)
                fc_out = self._align(fc, fa, out_ax)
                sh_s = self._axis_shape_expr(out_ax) or "None"
                m_t, m_f = self._fresh("_m"), self._fresh("_m")
                return (
                    f"_bean_where({cc}, lambda {m_t}: {tc_out}, lambda {m_f}: {fc_out}, _dev, {out_dt}, None, {sh_s}, None, {t_deps_s}, {f_deps_s})",
                    out_ax,
                    out_kind,
                )
            # General lazy tensor-masked path: untaken branches are skipped when all-True/all-False,
            # preserving zero-gradient autograd connectivity while never dividing by zero or faulting!
            self.needs_tensor_helpers = True
            cond_axes = self._union_axes(outer_ga, ca, active)
            m_t = self._fresh("_m")
            m_f = self._fresh("_m")
            self._guard_var, self._guard_axes = m_t, cond_axes
            try:
                tc, ta, tk = self._emit_expr(e.true_val, active)
            finally:
                self._guard_var, self._guard_axes = outer_g, outer_ga
            self._guard_var, self._guard_axes = m_f, cond_axes
            try:
                fc, fa, fk = self._emit_expr(e.false_val, active)
            finally:
                self._guard_var, self._guard_axes = outer_g, outer_ga
            out_ax = self._union_axes(self._union_axes(ca, ta, active), fa, active)
            out_kind = (
                "vec" if (tk == "vec" or fk == "vec")
                else ("bool" if (tk == "bool" and fk == "bool")
                      else ("i32" if (tk == "i32" and fk == "i32") else "f32"))
            )
            out_dt = "torch.int64" if out_kind == "i32" else ("torch.bool" if out_kind == "bool" else "torch.float32")
            cc_c = self._align(cc, ca, cond_axes)
            om_c = self._align(outer_g, outer_ga, cond_axes) if outer_g is not None else "None"
            tc_out = self._align(tc, ta, out_ax)
            fc_out = self._align(fc, fa, out_ax)
            sh_s = self._axis_shape_expr(out_ax) or "None"
            c_al_s = f"lambda _c: {self._align('_c', cond_axes, out_ax)}" if (cond_axes and cond_axes != out_ax) else "None"
            return (
                f"_bean_where({cc_c}, lambda {m_t}: {tc_out}, lambda {m_f}: {fc_out}, _dev, {out_dt}, {om_c}, {sh_s}, {c_al_s}, {t_deps_s}, {f_deps_s})",
                out_ax,
                out_kind,
            )
        if isinstance(e, LetExpr):
            saved_axes = dict(self.var_axes)
            saved_kind = dict(self.var_kind)
            parts: List[str] = []
            try:
                for st in e.stmts:
                    nm = st.targets[0]
                    sc, sa, sk = self._emit_expr(st.rhs, active)
                    parts.append(f"({nm} := {sc})")
                    self.var_axes[nm] = sa
                    self.var_kind[nm] = sk
                rc, ra, rk = self._emit_expr(e.result, active)
            finally:
                self.var_axes = saved_axes
                self.var_kind = saved_kind
            if not parts:
                return (rc, ra, rk)
            seq = ", ".join(parts + [rc])
            return (f"(lambda: ({seq})[-1])()", ra, rk)
        raise BeanCompileError(f"PyTorch emitter unsupported expression {type(e).__name__}")

    def _unpack_product_for_contraction(
        self, expr: Expr, deferred_prods: Dict[str, Tuple[Expr, Expr]]
    ) -> Optional[Tuple[Expr, Expr]]:
        """Detect a product (`L * R` or `scale(L, R)`) directly or through a single-use Let alias."""
        if isinstance(expr, BinOp) and expr.op in ("*", "scale"):
            return (expr.lhs, expr.rhs)
        if isinstance(expr, VarRef) and expr.name in deferred_prods:
            return deferred_prods[expr.name]
        return None

    def _emit_fold_body_and_reduce(
        self,
        f: TileFoldExpr,
        targets: List[str],
        outer_axes: Tuple[str, ...],
        fold_len_expr: str,
        indent: str,
    ) -> Tuple[List[str], Dict[str, Tuple[str, ...]], Dict[str, str]]:
        """Emit fold body + monoid reduction into `targets` with exact invariant & contraction handling."""
        minfo = self.tp.monoids[f.node_id]
        fold_axes = outer_axes + (f.var,)
        out_lines: List[str] = []
        res_axes: Dict[str, Tuple[str, ...]] = {}
        res_kind: Dict[str, str] = {}

        # Detect single-use product `let tmp = L * R` or `let tmp = scale(L, R)` returned directly as fold result
        # so we don't materialize the broadcasted product tensor before contracting!
        result_refs: Set[str] = set()
        if minfo.components in (("Sum",), ("SumVec",)) and isinstance(f.result, VarRef):
            result_refs.add(f.result.name)
        elif minfo.components == ("OnlineLSE", "Sum") and isinstance(f.result, TupleExpr) and isinstance(f.result.elems[1], VarRef):
            result_refs.add(f.result.elems[1].name)

        def _count_var_uses(e: Expr, nm: str) -> int:
            if isinstance(e, VarRef):
                return 1 if e.name == nm else 0
            if isinstance(e, IndexExpr):
                c = 1 if e.tensor == nm else 0
                return c + sum(_count_var_uses(ix, nm) for ix in e.indices if ix is not None)
            if isinstance(e, ContractExpr):
                return _count_var_uses(e.lhs, nm) + _count_var_uses(e.rhs, nm)
            if isinstance(e, UnaryOp):
                return _count_var_uses(e.arg, nm)
            if isinstance(e, BitOpExpr):
                return sum(_count_var_uses(a, nm) for a in e.args)
            if isinstance(e, BinOp):
                return _count_var_uses(e.lhs, nm) + _count_var_uses(e.rhs, nm)
            if isinstance(e, MaskExpr):
                return _count_var_uses(e.cond, nm) + _count_var_uses(e.true_val, nm) + _count_var_uses(e.false_val, nm)
            if isinstance(e, TupleExpr):
                return sum(_count_var_uses(x, nm) for x in e.elems)
            return 0

        absent_lets: Dict[str, Expr] = {}

        def _has_absent(e: Expr) -> bool:
            if isinstance(e, AbsentExpr):
                return True
            if isinstance(e, VarRef) and e.name in absent_lets:
                return True
            if isinstance(e, UnaryOp):
                return _has_absent(e.arg)
            if isinstance(e, BitOpExpr):
                return any(_has_absent(a) for a in e.args)
            if isinstance(e, BinOp):
                return _has_absent(e.lhs) or _has_absent(e.rhs)
            if isinstance(e, MaskExpr):
                return _has_absent(e.cond) or _has_absent(e.true_val) or _has_absent(e.false_val)
            if isinstance(e, TupleExpr):
                return any(_has_absent(x) for x in e.elems)
            return False

        def _unwrap_abs(e: Expr, amap: Dict[str, Expr]) -> Tuple[Optional[Expr], Expr]:
            if isinstance(e, VarRef) and e.name in amap:
                return _unwrap_abs(amap[e.name], amap)
            if isinstance(e, UnaryOp) and e.op == "lift_lse":
                c, inner = _unwrap_abs(e.arg, amap)
                return c, UnaryOp("lift_lse", inner)
            if isinstance(e, AbsentExpr):
                return BinOp("==", NumLit(0.0), NumLit(1.0)), NumLit(0.0)
            if isinstance(e, MaskExpr):
                if isinstance(e.false_val, AbsentExpr):
                    c2, v2 = _unwrap_abs(e.true_val, amap)
                    return (e.cond if c2 is None else BinOp("&&", e.cond, c2)), v2
                if isinstance(e.true_val, AbsentExpr):
                    c2, v2 = _unwrap_abs(e.false_val, amap)
                    neg = UnaryOp("!", e.cond)
                    return (neg if c2 is None else BinOp("&&", neg, c2)), v2
            return None, e

        deferred_prods: Dict[str, Tuple[Expr, Expr]] = {}
        for i_st, bst in enumerate(f.body_stmts):
            assert isinstance(bst, LetStmt)
            vn = bst.targets[0]
            if _has_absent(bst.rhs):
                absent_lets[vn] = bst.rhs
                continue
            if (
                vn in result_refs
                and isinstance(bst.rhs, BinOp)
                and bst.rhs.op in ("*", "scale")
                and all(_count_var_uses(later.rhs, vn) == 0 for later in f.body_stmts[i_st + 1:] if isinstance(later, LetStmt))
                and _count_var_uses(f.result, vn) == 1
            ):
                deferred_prods[vn] = (bst.rhs.lhs, bst.rhs.rhs)
                continue
            ec, ea, ek = self._emit_expr(bst.rhs, fold_axes)
            out_lines.append(f"{indent}{vn} = {ec}")
            self.var_axes[vn] = ea
            self.var_kind[vn] = ek

        whole_abs_c, res_unwrapped = _unwrap_abs(f.result, absent_lets)

        def _combine_opt_cond(c1: Optional[Expr], c2: Optional[Expr]) -> Optional[Expr]:
            if c1 is None:
                return c2
            if c2 is None:
                return c1
            return BinOp("&&", c1, c2)

        def emit_sum_reduce(expr: Expr, tgt: str) -> None:
            c_part, inner_e = _unwrap_abs(expr, absent_lets)
            eff_c = _combine_opt_cond(whole_abs_c, c_part)
            if eff_c is not None:
                expr = MaskExpr(eff_c, inner_e, NumLit(0.0))
            prod = self._unpack_product_for_contraction(expr, deferred_prods)
            if prod is not None:
                lc, la, _ = self._emit_expr(prod[0], fold_axes)
                rc, ra, _ = self._emit_expr(prod[1], fold_axes)
                cc, ca = self._emit_contract_pair(lc, la, rc, ra, f.var, outer_axes, fold_len_expr)
                out_lines.append(f"{indent}{tgt} = {cc}")
                res_axes[tgt] = ca
                res_kind[tgt] = "f32"
                return
            rc, ra, _ = self._emit_expr(expr, fold_axes)
            if f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                out_lines.append(f"{indent}{tgt} = ({rc}).sum(dim={d_ax})")
                res_axes[tgt] = rem
            else:
                out_lines.append(f"{indent}{tgt} = ({rc}) * float({fold_len_expr})")
                res_axes[tgt] = ra
            res_kind[tgt] = "f32"

        def emit_max_reduce(expr: Expr, tgt: str) -> None:
            c_part, inner_e = _unwrap_abs(expr, absent_lets)
            eff_c = _combine_opt_cond(whole_abs_c, c_part)
            if eff_c is not None:
                cc, ca, ck = self._emit_expr(eff_c, fold_axes)
                val_e = MaskExpr(eff_c, inner_e, NumLit(0.0)) if _expr_may_fault(inner_e) else inner_e
                rc, ra, rk = self._emit_expr(val_e, fold_axes)
                u_ax = self._union_axes(ca, ra, fold_axes)
                c_al = self._to_tensor(self._align(cc, ca, u_ax), u_ax if ca else (), ck)
                r_al = self._to_tensor(self._align(rc, ra, u_ax), u_ax if ra else (), rk)
                if f.var in u_ax:
                    d_ax = u_ax.index(f.var)
                    rem = tuple(ax for ax in u_ax if ax != f.var)
                    out_lines.append(f"{indent}{tgt} = torch.where({c_al}, {r_al}, float('-inf')).amax(dim={d_ax})")
                    res_axes[tgt] = rem
                else:
                    out_lines.append(f"{indent}{tgt} = torch.where({c_al}, {r_al}, float('-inf'))")
                    res_axes[tgt] = u_ax
                res_kind[tgt] = "f32"
                return
            rc, ra, _ = self._emit_expr(inner_e, fold_axes)
            if f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                out_lines.append(f"{indent}{tgt} = ({rc}).amax(dim={d_ax})")
                res_axes[tgt] = rem
            else:
                out_lines.append(f"{indent}{tgt} = {rc}")
                res_axes[tgt] = ra
            res_kind[tgt] = "f32"

        def emit_lse_reduce(expr: Expr, tm: str, tl: str) -> None:
            c_part, inner_e = _unwrap_abs(expr, absent_lets)
            eff_c = _combine_opt_cond(whole_abs_c, c_part)
            if eff_c is not None:
                cc, ca, ck = self._emit_expr(eff_c, fold_axes)
                val_e = MaskExpr(eff_c, inner_e, NumLit(0.0)) if _expr_may_fault(inner_e) else inner_e
                rc, ra, rk = self._emit_expr(val_e, fold_axes)
                u_ax = self._union_axes(ca, ra, fold_axes)
                c_al = self._to_tensor(self._align(cc, ca, u_ax), u_ax if ca else (), ck)
                r_al = self._to_tensor(self._align(rc, ra, u_ax), u_ax if ra else (), rk)
                self.needs_tensor_helpers = True
                if f.var in u_ax:
                    d_ax = u_ax.index(f.var)
                    rem = tuple(ax for ax in u_ax if ax != f.var)
                    c_t = self._fresh("_lse_c")
                    x_t = self._fresh("_lse_x")
                    any_t = self._fresh("_lse_any")
                    ms_t = self._fresh("_lse_ms")
                    out_lines.append(f"{indent}{c_t} = ({c_al}).bool()")
                    out_lines.append(f"{indent}{x_t} = {r_al}")
                    out_lines.append(f"{indent}{any_t} = {c_t}.any(dim={d_ax})")
                    out_lines.append(f"{indent}{tm} = torch.where({c_t}, {x_t}, float('-inf')).amax(dim={d_ax})")
                    out_lines.append(f"{indent}{ms_t} = torch.where({any_t}, {tm}, 0.0)")
                    out_lines.append(f"{indent}{tl} = torch.where({c_t}, torch.exp({x_t} - {ms_t}.unsqueeze({d_ax})), 0.0).sum(dim={d_ax})")
                    res_axes[tm] = rem
                    res_axes[tl] = rem
                else:
                    out_lines.append(f"{indent}{tm} = torch.where({c_al}, {r_al}, float('-inf'))")
                    out_lines.append(f"{indent}{tl} = torch.where({c_al}, float({fold_len_expr}), 0.0)")
                    res_axes[tm] = u_ax
                    res_axes[tl] = u_ax
                res_kind[tm] = "f32"
                res_kind[tl] = "f32"
                return
            rc, ra, _ = self._emit_expr(inner_e, fold_axes)
            if f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                tmp = self._fresh("_lse_x")
                out_lines.append(f"{indent}{tmp} = {rc}")
                out_lines.append(f"{indent}{tm} = {tmp}.amax(dim={d_ax})")
                out_lines.append(f"{indent}{tl} = torch.exp({tmp} - {tm}.unsqueeze({d_ax})).sum(dim={d_ax})")
                res_axes[tm] = rem
                res_axes[tl] = rem
            else:
                out_lines.append(f"{indent}{tm} = {rc}")
                out_lines.append(f"{indent}{tl} = float({fold_len_expr})")
                res_axes[tm] = ra
                res_axes[tl] = ()
            res_kind[tm] = "f32"
            res_kind[tl] = "f32"

        def emit_min_reduce(expr: Expr, tgt: str) -> None:
            c_part, inner_e = _unwrap_abs(expr, absent_lets)
            eff_c = _combine_opt_cond(whole_abs_c, c_part)
            val_e = MaskExpr(eff_c, inner_e, NumLit(0.0)) if (eff_c is not None and _expr_may_fault(inner_e)) else inner_e
            rc, ra, rk = self._emit_expr(val_e, fold_axes)
            if eff_c is not None:
                cc, ca, ck = self._emit_expr(eff_c, fold_axes)
                u_ax = self._union_axes(ra, ca, fold_axes)
                r_al = self._to_tensor(self._align(rc, ra, u_ax), u_ax if ra else (), rk)
                c_al = self._to_tensor(self._align(cc, ca, u_ax), u_ax if ca else (), ck)
                if f.var in u_ax:
                    d_ax = u_ax.index(f.var)
                    rem = tuple(ax for ax in u_ax if ax != f.var)
                    out_lines.append(f"{indent}{tgt} = torch.where({c_al}, {r_al}, float('inf')).amin(dim={d_ax})")
                    res_axes[tgt] = rem
                else:
                    out_lines.append(f"{indent}{tgt} = torch.where({c_al}, {r_al}, float('inf'))")
                    res_axes[tgt] = u_ax
            elif f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                out_lines.append(f"{indent}{tgt} = ({rc}).amin(dim={d_ax})")
                res_axes[tgt] = rem
            else:
                out_lines.append(f"{indent}{tgt} = {rc}")
                res_axes[tgt] = ra
            res_kind[tgt] = "f32"

        def emit_welford_reduce(expr: Expr, tc: str, tm: str, tq: str) -> None:
            c_part, inner_e = _unwrap_abs(expr, absent_lets)
            eff_c = _combine_opt_cond(whole_abs_c, c_part)
            val_e = MaskExpr(eff_c, inner_e, NumLit(0.0)) if (eff_c is not None and _expr_may_fault(inner_e)) else inner_e
            rc, ra, rk = self._emit_expr(val_e, fold_axes)
            if eff_c is not None:
                cc, ca, ck = self._emit_expr(eff_c, fold_axes)
                u_ax = self._union_axes(ra, ca, fold_axes)
                r_al = self._to_tensor(self._align(rc, ra, u_ax), u_ax if ra else (), rk)
                c_al = self._to_tensor(self._align(cc, ca, u_ax), u_ax if ca else (), ck)
                d_ax = u_ax.index(f.var) if f.var in u_ax else -1
                rem = tuple(ax for ax in u_ax if ax != f.var)
                xt = self._fresh("_wf_x")
                ct = self._fresh("_wf_c")
                out_lines.append(f"{indent}{xt} = {r_al}")
                out_lines.append(f"{indent}{ct} = ({c_al}).float()")
                if d_ax >= 0:
                    out_lines.append(f"{indent}{tc} = {ct}.sum(dim={d_ax})")
                    out_lines.append(f"{indent}{tm} = torch.where({tc} > 0, ({xt} * {ct}).sum(dim={d_ax}) / torch.clamp({tc}, min=1.0), 0.0)")
                    out_lines.append(f"{indent}{tq} = (({xt} - {tm}.unsqueeze({d_ax})) ** 2 * {ct}).sum(dim={d_ax})")
                else:
                    out_lines.append(f"{indent}{tc} = {ct} * float({fold_len_expr})")
                    out_lines.append(f"{indent}{tm} = torch.where({ct} > 0, {xt}, 0.0)")
                    out_lines.append(f"{indent}{tq} = torch.zeros_like({tm})")
                res_axes[tc] = rem; res_axes[tm] = rem; res_axes[tq] = rem
            elif f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                xt = self._fresh("_wf_x")
                out_lines.append(f"{indent}{xt} = {rc}")
                out_lines.append(f"{indent}{tc} = float({fold_len_expr})")
                out_lines.append(f"{indent}{tm} = {xt}.mean(dim={d_ax})")
                out_lines.append(f"{indent}{tq} = (({xt} - {tm}.unsqueeze({d_ax})) ** 2).sum(dim={d_ax})")
                res_axes[tc] = (); res_axes[tm] = rem; res_axes[tq] = rem
            else:
                out_lines.append(f"{indent}{tc} = float({fold_len_expr})")
                out_lines.append(f"{indent}{tm} = {rc}")
                out_lines.append(f"{indent}{tq} = 0.0")
                res_axes[tc] = (); res_axes[tm] = ra; res_axes[tq] = ()
            res_kind[tc] = "f32"; res_kind[tm] = "f32"; res_kind[tq] = "f32"

        def emit_arg_reduce(expr: Expr, tv: str, ti: str, is_max: bool) -> None:
            rc, ra, _ = self._emit_expr(expr, fold_axes)
            if f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                tmp = self._fresh("_arg_x")
                out_lines.append(f"{indent}{tmp} = {rc}")
                fn = "torch.max" if is_max else "torch.min"
                out_lines.append(f"{indent}{tv}, {ti} = {fn}({tmp}, dim={d_ax})")
                out_lines.append(f"{indent}{ti} = {ti}.to(torch.int32)")
                res_axes[tv] = rem; res_axes[ti] = rem
            else:
                out_lines.append(f"{indent}{tv} = {rc}")
                out_lines.append(f"{indent}{ti} = 0")
                res_axes[tv] = ra; res_axes[ti] = ()
            res_kind[tv] = "f32"; res_kind[ti] = "i32"

        def emit_entropy_reduce(expr: Expr, tm: str, tl: str, ts: str) -> None:
            rc, ra, _ = self._emit_expr(expr, fold_axes)
            if f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                tmp = self._fresh("_ent_x")
                wt = self._fresh("_ent_w")
                out_lines.append(f"{indent}{tmp} = {rc}")
                out_lines.append(f"{indent}{tm} = {tmp}.amax(dim={d_ax})")
                out_lines.append(f"{indent}{wt} = torch.exp({tmp} - {tm}.unsqueeze({d_ax}))")
                out_lines.append(f"{indent}{tl} = {wt}.sum(dim={d_ax})")
                out_lines.append(f"{indent}{ts} = ({wt} * {tmp}).sum(dim={d_ax})")
                res_axes[tm] = rem; res_axes[tl] = rem; res_axes[ts] = rem
            else:
                out_lines.append(f"{indent}{tm} = {rc}")
                out_lines.append(f"{indent}{tl} = float({fold_len_expr})")
                out_lines.append(f"{indent}{ts} = ({rc}) * float({fold_len_expr})")
                res_axes[tm] = ra; res_axes[tl] = (); res_axes[ts] = ra
            res_kind[tm] = "f32"; res_kind[tl] = "f32"; res_kind[ts] = "f32"

        def emit_topk_reduce(expr: Expr, tv: str, ti: str, k_val: int) -> None:
            rc, ra, _ = self._emit_expr(expr, fold_axes)
            if f.var in ra:
                d_ax = ra.index(f.var)
                rem = tuple(ax for ax in ra if ax != f.var)
                tmp = self._fresh("_tk_x")
                out_lines.append(f"{indent}{tmp} = {rc}")
                out_lines.append(f"{indent}{tv}, {ti} = torch.topk({tmp}, k=min({k_val}, {tmp}.shape[{d_ax}]), dim={d_ax}, largest=True, sorted=True)")
                if d_ax != len(ra) - 1:
                    out_lines.append(f"{indent}{tv} = {tv}.movedim({d_ax}, -1)")
                    out_lines.append(f"{indent}{ti} = {ti}.movedim({d_ax}, -1)")
                out_lines.append(f"{indent}{ti} = {ti}.to(torch.int32)")
                res_axes[tv] = rem + ("__vec__",); res_axes[ti] = rem + ("__vec__",)
            else:
                raise BeanCompileError("TopK fold input must depend on fold variable")
            res_kind[tv] = f"vec:{k_val}"; res_kind[ti] = f"ivec:{k_val}"

        if minfo.components == ("OnlineSoftmax",):
            assert isinstance(res_unwrapped, TupleExpr) and len(res_unwrapped.elems) == 2
            sc_c, sc_e = _unwrap_abs(res_unwrapped.elems[0], absent_lets)
            vc_c, vc_e = _unwrap_abs(res_unwrapped.elems[1], absent_lets)
            sm_act_c = _combine_opt_cond(whole_abs_c, _combine_opt_cond(sc_c, vc_c))
            sc_emit = MaskExpr(sm_act_c, sc_e, NumLit(0.0)) if (sm_act_c is not None and _expr_may_fault(sc_e)) else sc_e
            sc, sa, sk = self._emit_expr(sc_emit, fold_axes)
            vc, va, _ = self._emit_expr(vc_e, fold_axes)
            tm, tl, to = targets[0], targets[1], targets[2]
            if sm_act_c is not None:
                cc, ca, ck = self._emit_expr(sm_act_c, fold_axes)
                u_sa = self._union_axes(sa, ca, fold_axes)
                s_al = self._to_tensor(self._align(sc, sa, u_sa), u_sa if sa else (), sk)
                c_al = self._to_tensor(self._align(cc, ca, u_sa), u_sa if ca else (), ck)
                self.needs_tensor_helpers = True
                if f.var not in u_sa:
                    out_lines.append(f"{indent}{tm} = torch.where({c_al}, {s_al}, float('-inf'))")
                    out_lines.append(f"{indent}{tl} = torch.where({c_al}, float({fold_len_expr}), 0.0)")
                    v_sum = f"({vc}).sum(dim={va.index(f.var)})" if f.var in va else f"({vc}) * float({fold_len_expr})"
                    v_rem = tuple(ax for ax in va if ax != f.var)
                    out_lines.append(f"{indent}{to} = torch.where(({c_al}).unsqueeze(-1), {v_sum}, 0.0)")
                    res_axes[tm] = u_sa
                    res_axes[tl] = u_sa
                    res_axes[to] = tuple("__vec__" if ax == "__slice__" else ax for ax in v_rem)
                else:
                    s_dim = u_sa.index(f.var)
                    s_rem = tuple(ax for ax in u_sa if ax != f.var)
                    s_tmp = self._fresh("_sm_s")
                    c_tmp = self._fresh("_sm_c")
                    any_t = self._fresh("_sm_any")
                    ms_t = self._fresh("_sm_ms")
                    w_tmp = self._fresh("_sm_w")
                    out_lines.append(f"{indent}{s_tmp} = {s_al}")
                    out_lines.append(f"{indent}{c_tmp} = ({c_al}).bool()")
                    out_lines.append(f"{indent}{any_t} = {c_tmp}.any(dim={s_dim})")
                    out_lines.append(f"{indent}{tm} = torch.where({c_tmp}, {s_tmp}, float('-inf')).amax(dim={s_dim})")
                    out_lines.append(f"{indent}{ms_t} = torch.where({any_t}, {tm}, 0.0)")
                    out_lines.append(f"{indent}{w_tmp} = torch.where({c_tmp}, torch.exp({s_tmp} - {ms_t}.unsqueeze({s_dim})), 0.0)")
                    out_lines.append(f"{indent}{tl} = {w_tmp}.sum(dim={s_dim})")
                    oc, oa = self._emit_contract_pair(w_tmp, u_sa, vc, va, f.var, outer_axes + ("__slice__",), fold_len_expr)
                    out_lines.append(f"{indent}{to} = {oc}")
                    res_axes[tm] = s_rem
                    res_axes[tl] = s_rem
                    res_axes[to] = tuple("__vec__" if ax == "__slice__" else ax for ax in oa)
            elif f.var not in sa:
                out_lines.append(f"{indent}{tm} = {sc}")
                out_lines.append(f"{indent}{tl} = float({fold_len_expr})")
                if f.var in va:
                    v_dim = va.index(f.var)
                    v_rem = tuple(ax for ax in va if ax != f.var)
                    out_lines.append(f"{indent}{to} = ({vc}).sum(dim={v_dim})")
                else:
                    v_rem = va
                    out_lines.append(f"{indent}{to} = ({vc}) * float({fold_len_expr})")
                res_axes[tm] = sa
                res_axes[tl] = ()
                res_axes[to] = tuple("__vec__" if ax == "__slice__" else ax for ax in v_rem)
            else:
                s_dim = sa.index(f.var)
                s_rem = tuple(ax for ax in sa if ax != f.var)
                s_tmp = self._fresh("_sm_s")
                w_tmp = self._fresh("_sm_w")
                out_lines.append(f"{indent}{s_tmp} = {sc}")
                out_lines.append(f"{indent}{tm} = {s_tmp}.amax(dim={s_dim})")
                out_lines.append(f"{indent}{w_tmp} = torch.exp({s_tmp} - {tm}.unsqueeze({s_dim}))")
                out_lines.append(f"{indent}{tl} = {w_tmp}.sum(dim={s_dim})")
                oc, oa = self._emit_contract_pair(w_tmp, sa, vc, va, f.var, outer_axes + ("__slice__",), fold_len_expr)
                out_lines.append(f"{indent}{to} = {oc}")
                res_axes[tm] = s_rem
                res_axes[tl] = s_rem
                res_axes[to] = tuple("__vec__" if ax == "__slice__" else ax for ax in oa)
            res_kind[tm] = "f32"
            res_kind[tl] = "f32"
            res_kind[to] = f"vec:{minfo.vec_dim}"
        elif minfo.components == ("SumVec",):
            tgt = targets[0]
            prod = self._unpack_product_for_contraction(f.result, deferred_prods)
            if prod is not None:
                lc, la, _ = self._emit_expr(prod[0], fold_axes)
                rc, ra, _ = self._emit_expr(prod[1], fold_axes)
                oc, oa = self._emit_contract_pair(lc, la, rc, ra, f.var, outer_axes + ("__slice__",), fold_len_expr)
                out_lines.append(f"{indent}{tgt} = {oc}")
                res_axes[tgt] = tuple("__vec__" if ax == "__slice__" else ax for ax in oa)
            else:
                vc, va, _ = self._emit_expr(f.result, fold_axes)
                if f.var in va:
                    v_dim = va.index(f.var)
                    v_rem = tuple(ax for ax in va if ax != f.var)
                    out_lines.append(f"{indent}{tgt} = ({vc}).sum(dim={v_dim})")
                else:
                    v_rem = va
                    out_lines.append(f"{indent}{tgt} = ({vc}) * float({fold_len_expr})")
                res_axes[tgt] = tuple("__vec__" if ax == "__slice__" else ax for ax in v_rem)
            res_kind[tgt] = f"vec:{minfo.vec_dim}"
        else:
            # Generic compositional dispatch for ANY scalar/TopK/N-ary Product monoid!
            elems = list(res_unwrapped.elems) if (minfo.input_arity > 1 and isinstance(res_unwrapped, TupleExpr)) else [res_unwrapped]
            tpos = 0
            for comp, el in zip(minfo.components, elems):
                if comp == "Sum":
                    emit_sum_reduce(el, targets[tpos]); tpos += 1
                elif comp == "Max":
                    emit_max_reduce(el, targets[tpos]); tpos += 1
                elif comp == "Min":
                    emit_min_reduce(el, targets[tpos]); tpos += 1
                elif comp == "OnlineLSE":
                    emit_lse_reduce(el, targets[tpos], targets[tpos + 1]); tpos += 2
                elif comp == "Welford":
                    emit_welford_reduce(el, targets[tpos], targets[tpos + 1], targets[tpos + 2]); tpos += 3
                elif comp == "ArgMin":
                    emit_arg_reduce(el, targets[tpos], targets[tpos + 1], is_max=False); tpos += 2
                elif comp == "ArgMax":
                    emit_arg_reduce(el, targets[tpos], targets[tpos + 1], is_max=True); tpos += 2
                elif comp == "Entropy":
                    emit_entropy_reduce(el, targets[tpos], targets[tpos + 1], targets[tpos + 2]); tpos += 3
                elif comp.startswith("TopK(") and comp.endswith(")"):
                    emit_topk_reduce(el, targets[tpos], targets[tpos + 1], int(comp[5:-1])); tpos += 2
                else:
                    raise BeanCompileError(f"PyTorch emitter unsupported monoid component {comp!r}")

        return out_lines, res_axes, res_kind

    def _emit_tile_fold(self, targets: List[str], f: TileFoldExpr, outer_axes: Tuple[str, ...]) -> None:
        minfo = self.tp.monoids[f.node_id]
        self.var_dim[f.var] = f.bound
        has_contract = any(_stmt_has_contract(s) for s in f.body_stmts) or _expr_has_contract(f.result)
        supports_chunked = minfo.components in (
            ("Sum",), ("SumVec",), ("Max",), ("OnlineLSE",), ("OnlineLSE", "Sum"), ("OnlineSoftmax",),
        )
        self.lines.append(f"    # tile_fold {f.var} in 0..{f.bound} using {f.monoid}")

        if not has_contract or not supports_chunked:
            flines, r_ax, r_kd = self._emit_fold_body_and_reduce(f, targets, outer_axes, f.bound, "    ")
            self.lines.extend(flines)
            self.var_axes.update(r_ax)
            self.var_kind.update(r_kd)
            return

        # Contracting tile_fold: emit fast unchunked path + monoid-exact chunked streaming path!
        # Auto-chunks when outer_elems * fold_bound > 2M floats (~8 MB) OR when caller passes `chunk_size`.
        outer_prod = " * ".join(self.var_dim[ax] for ax in outer_axes) if outer_axes else "1"
        cs_var = self._fresh("_cs")
        self.lines.append(
            f"    {cs_var} = chunk_size if chunk_size is not None else "
            f"(max(1, min({f.bound}, 2097152 // max(1, {outer_prod}))) if ({outer_prod}) * {f.bound} > 2097152 and {f.bound} > 256 else None)"
        )

        # Save emitter state so both branches start cleanly
        saved_axes = dict(self.var_axes)
        saved_kind = dict(self.var_kind)

        # Generate unchunked fast path lines (single fused matmul/einsum)
        u_lines, u_ax, u_kd = self._emit_fold_body_and_reduce(f, targets, outer_axes, f.bound, "        ")

        # Generate chunked streaming path lines (exact associative monoid combine, autograd-safe)
        self.var_axes = dict(saved_axes)
        self.var_kind = dict(saved_kind)
        c0_v = self._fresh("_c0")
        c1_v = self._fresh("_c1")
        clen_v = self._fresh("_clen")
        c_targets = [f"_ch_{t}" for t in targets]
        self.chunk_slice[f.var] = (c0_v, c1_v)
        c_lines, c_ax, c_kd = self._emit_fold_body_and_reduce(f, c_targets, outer_axes, clen_v, "            ")
        del self.chunk_slice[f.var]

        def _expand_to_axes(expr_s: str, src_ax: Tuple[str, ...], tgt_ax: Tuple[str, ...], vec_dim: Optional[str] = None) -> str:
            dims = [vec_dim if ax == "__vec__" else self.var_dim[ax] for ax in tgt_ax]
            sh_s = _shape_tuple_str(dims) if dims else "()"
            if not src_ax:
                self.needs_tensor_helpers = True
                return f"_bean_fill({expr_s}, {sh_s}, _dev, torch.float32)"
            al = self._align(expr_s, src_ax, tgt_ax)
            if len(src_ax) < len(tgt_ax):
                return f"({al}).expand({sh_s})"
            return al

        # Compute post-alignment for unchunked branch, chunked init (_c0 == 0), and combine (_c0 > 0)
        # so unchunked, 1-chunk, and multi-chunk paths always preserve exact axis/shape invariants.
        u_post_lines: List[str] = []
        init_lines: List[str] = [f"                {t} = {ct}" for t, ct in zip(targets, c_targets)]
        combine_lines: List[str] = []

        if minfo.components == ("Sum",) or minfo.components == ("SumVec",):
            combine_lines.append(f"                {targets[0]} = {targets[0]} + {c_targets[0]}")
        elif minfo.components == ("Max",):
            self.needs_tensor_helpers = True
            combine_lines.append(
                f"                {targets[0]} = torch.maximum(_bean_to_tensor({targets[0]}, _dev, torch.float32), "
                f"_bean_to_tensor({c_targets[0]}, _dev, torch.float32))"
            )
        elif minfo.components in (("OnlineLSE",), ("OnlineLSE", "Sum")):
            tm, tl = targets[0], targets[1]
            cm, cl = c_targets[0], c_targets[1]
            mn = self._fresh("_mn")
            a1 = self._fresh("_a1")
            a2 = self._fresh("_a2")
            self.needs_tensor_helpers = True
            m_ax = u_ax[tm]
            l_ax = u_ax[tl]
            comb_l_ax = self._union_axes(l_ax, m_ax, outer_axes)
            if comb_l_ax != l_ax:
                u_post_lines.append(f"        {tl} = {_expand_to_axes(tl, l_ax, comb_l_ax)}")
                init_lines[1] = f"                {tl} = {_expand_to_axes(cl, l_ax, comb_l_ax)}"
                u_ax[tl] = comb_l_ax
            combine_lines.append(
                f"                {mn} = torch.where((_bean_to_tensor({tl}, _dev, torch.float32) > 0.0) & (_bean_to_tensor({cl}, _dev, torch.float32) > 0.0), "
                f"torch.maximum(_bean_to_tensor({tm}, _dev, torch.float32), _bean_to_tensor({cm}, _dev, torch.float32)), "
                f"torch.where(_bean_to_tensor({tl}, _dev, torch.float32) > 0.0, _bean_to_tensor({tm}, _dev, torch.float32), _bean_to_tensor({cm}, _dev, torch.float32)))"
            )
            combine_lines.append(f"                {a1} = torch.where(_bean_to_tensor({tl}, _dev, torch.float32) > 0.0, torch.exp({tm} - {mn}), 0.0)")
            combine_lines.append(f"                {a2} = torch.where(_bean_to_tensor({cl}, _dev, torch.float32) > 0.0, torch.exp({cm} - {mn}), 0.0)")
            a1_l = self._align(a1, m_ax, comb_l_ax)
            a2_l = self._align(a2, m_ax, comb_l_ax)
            cl_l = self._align(cl, l_ax, comb_l_ax)
            combine_lines.append(f"                {tl} = {tl} * {a1_l} + {cl_l} * {a2_l}")
            combine_lines.append(f"                {tm} = {mn}")
            if minfo.components == ("OnlineLSE", "Sum"):
                combine_lines.append(f"                {targets[2]} = {targets[2]} + {c_targets[2]}")
        elif minfo.components == ("OnlineSoftmax",):
            tm, tl, to = targets[0], targets[1], targets[2]
            cm, cl, co = c_targets[0], c_targets[1], c_targets[2]
            mn = self._fresh("_mn")
            a1 = self._fresh("_a1")
            a2 = self._fresh("_a2")
            self.needs_tensor_helpers = True
            m_ax = u_ax[tm]
            l_ax = u_ax[tl]
            o_ax = u_ax[to]
            o_outer = o_ax[:-1]
            comb_l_ax = self._union_axes(l_ax, m_ax, outer_axes)
            comb_outer = self._union_axes(m_ax, o_outer, outer_axes)
            comb_o_ax = comb_outer + ("__vec__",)
            if comb_l_ax != l_ax:
                u_post_lines.append(f"        {tl} = {_expand_to_axes(tl, l_ax, comb_l_ax)}")
                init_lines[1] = f"                {tl} = {_expand_to_axes(cl, l_ax, comb_l_ax)}"
                u_ax[tl] = comb_l_ax
            if comb_outer != o_outer:
                u_post_lines.append(f"        {to} = {_expand_to_axes(to, o_ax, comb_o_ax, minfo.vec_dim)}")
                init_lines[2] = f"                {to} = {_expand_to_axes(co, o_ax, comb_o_ax, minfo.vec_dim)}"
                u_ax[to] = comb_o_ax
            combine_lines.append(
                f"                {mn} = torch.where((_bean_to_tensor({tl}, _dev, torch.float32) > 0.0) & (_bean_to_tensor({cl}, _dev, torch.float32) > 0.0), "
                f"torch.maximum(_bean_to_tensor({tm}, _dev, torch.float32), _bean_to_tensor({cm}, _dev, torch.float32)), "
                f"torch.where(_bean_to_tensor({tl}, _dev, torch.float32) > 0.0, _bean_to_tensor({tm}, _dev, torch.float32), _bean_to_tensor({cm}, _dev, torch.float32)))"
            )
            combine_lines.append(f"                {a1} = torch.where(_bean_to_tensor({tl}, _dev, torch.float32) > 0.0, torch.exp({tm} - {mn}), 0.0)")
            combine_lines.append(f"                {a2} = torch.where(_bean_to_tensor({cl}, _dev, torch.float32) > 0.0, torch.exp({cm} - {mn}), 0.0)")
            a1_l = self._align(a1, m_ax, comb_l_ax)
            a2_l = self._align(a2, m_ax, comb_l_ax)
            cl_l = self._align(cl, l_ax, comb_l_ax)
            combine_lines.append(f"                {tl} = {tl} * {a1_l} + {cl_l} * {a2_l}")
            a1_al = self._align(a1, m_ax, comb_outer)
            a2_al = self._align(a2, m_ax, comb_outer)
            a1_u = f"({a1_al}).unsqueeze(-1)" if m_ax else a1_al
            a2_u = f"({a2_al}).unsqueeze(-1)" if m_ax else a2_al
            co_al = self._align(co, o_ax, comb_o_ax)
            combine_lines.append(f"                {to} = {to} * {a1_u} + {co_al} * {a2_u}")
            combine_lines.append(f"                {tm} = {mn}")

        # Emit both branches cleanly (with scalar-bounded symbolic interval / disjoint-union skipping)
        skip_plan = extract_fold_active_interval(f, minfo, self.tp, outer_axes)
        use_py_skip = (
            skip_plan is not None
            and skip_plan.runtime_full_guard is None
            and all(
                iv.lo.free_vars().isdisjoint(outer_axes) and iv.hi.free_vars().isdisjoint(outer_axes)
                for iv in skip_plan.active_intervals()
            )
        )
        self.lines.append(f"    if {cs_var} is None or {cs_var} >= {f.bound}:")
        self.lines.extend(u_lines)
        self.lines.extend(u_post_lines)
        self.lines.append("    else:")
        if use_py_skip:
            assert skip_plan is not None
            raw_ivs_v = self._fresh("_skip_raw")
            segs_v = self._fresh("_skip_segs")
            init_flag_v = self._fresh("_skip_init")
            slo_v = self._fresh("_slo")
            shi_v = self._fresh("_shi")
            iv_exprs = ", ".join(
                f"(max(0, min({f.bound}, int({iv.lo.to_pyexpr()}))), max(0, min({f.bound}, int({iv.hi.to_pyexpr()}))))"
                for iv in skip_plan.active_intervals()
            )
            self.lines.append(f"        {raw_ivs_v} = sorted([{iv_exprs}])")
            self.lines.append(f"        {segs_v} = []")
            self.lines.append(f"        for {slo_v}, {shi_v} in {raw_ivs_v}:")
            self.lines.append(f"            if {slo_v} >= {shi_v}:")
            self.lines.append("                continue")
            self.lines.append(f"            if {segs_v} and {slo_v} <= {segs_v}[-1][1]:")
            self.lines.append(f"                {segs_v}[-1] = ({segs_v}[-1][0], max({segs_v}[-1][1], {shi_v}))")
            self.lines.append("            else:")
            self.lines.append(f"                {segs_v}.append(({slo_v}, {shi_v}))")
            self.lines.append(f"        if not {segs_v}:")
            self.lines.append(f"            {segs_v} = [(0, {f.bound})]")
            self.lines.append(f"        {init_flag_v} = False")
            self.lines.append(f"        for {slo_v}, {shi_v} in {segs_v}:")
            self.lines.append(f"            for {c0_v} in range({slo_v}, {shi_v}, {cs_var}):")
            self.lines.append(f"                {c1_v} = min({c0_v} + {cs_var}, {shi_v})")
            self.lines.append(f"                {clen_v} = {c1_v} - {c0_v}")
            for ln in c_lines:
                self.lines.append("    " + ln)
            self.lines.append(f"                if not {init_flag_v}:")
            for ln in init_lines:
                self.lines.append("    " + ln)
            self.lines.append(f"                    {init_flag_v} = True")
            self.lines.append("                else:")
            for ln in combine_lines:
                self.lines.append("    " + ln)
        else:
            self.lines.append(f"        for {c0_v} in range(0, {f.bound}, {cs_var}):")
            self.lines.append(f"            {c1_v} = min({c0_v} + {cs_var}, {f.bound})")
            self.lines.append(f"            {clen_v} = {c1_v} - {c0_v}")
            self.lines.extend(c_lines)
            self.lines.append(f"            if {c0_v} == 0:")
            self.lines.extend(init_lines)
            self.lines.append("            else:")
            self.lines.extend(combine_lines)

        self.var_axes = dict(saved_axes)
        self.var_kind = dict(saved_kind)
        self.var_axes.update(u_ax)
        self.var_kind.update(u_kd)

    def _emit_store(self, st: StoreStmt, active: Tuple[str, ...]) -> None:
        out_p = self.tp.output_map[st.target]
        dt = "torch.int64" if (out_p.dtype == "u32" and st.target in self.prealloc_outs) else _TORCH_DTYPE[out_p.dtype]
        rc, ra, rk = self._emit_expr(st.rhs, active)

        def _cast_out(expr_s: str) -> str:
            if out_p.dtype == "f8e4m3":
                return f"torch.clamp(({expr_s}).float(), -448.0, 448.0).to({dt})"
            if out_p.dtype == "f8e5m2":
                return f"torch.clamp(({expr_s}).float(), -57344.0, 57344.0).to({dt})"
            if out_p.dtype == "i8":
                self.needs_tensor_helpers = True
                return f"torch.clamp(_bean_round(torch.where(torch.isnan(({expr_s}).float()), 0.0, ({expr_s}).float())), -128.0, 127.0).to({dt})"
            if out_p.dtype == "u8":
                self.needs_tensor_helpers = True
                return f"torch.clamp(_bean_round(torch.where(torch.isnan(({expr_s}).float()), 0.0, ({expr_s}).float())), 0.0, 255.0).to({dt})"
            if out_p.dtype in ("i4x2", "f4e2m1x2"):
                return f"(({expr_s}).to(torch.int32) & 0xFF).to({dt})"
            if out_p.dtype == "u32":
                return f"(({expr_s}).to(torch.int64) & 0xFFFFFFFF).to({dt})"
            return f"({expr_s}).to({dt})"

        slice_parts: List[str] = []
        idx_axes: List[str] = []
        has_static = False
        has_indirect = False
        for ix in st.indices:
            if isinstance(ix, VarRef) and ix.name in active:
                slice_parts.append(":")
                idx_axes.append(ix.name)
            elif isinstance(ix, NumLit):
                has_static = True
                slice_parts.append(str(int(ix.value)))
            else:
                has_indirect = True

        # Combine any active statement-level `IfStmt` predicates
        pred_code: Optional[str] = None
        pred_axes: Tuple[str, ...] = ()
        if self._stmt_conds:
            for cc_i, ca_i in self._stmt_conds:
                if pred_code is None:
                    pred_code, pred_axes = cc_i, ca_i
                else:
                    u_ax = self._union_axes(pred_axes, ca_i, active)
                    p_al = self._to_tensor(self._align(pred_code, pred_axes, u_ax), u_ax if pred_axes else (), "bool")
                    c_al = self._to_tensor(self._align(cc_i, ca_i, u_ax), u_ax if ca_i else (), "bool")
                    pred_code = f"(({p_al}).bool() & ({c_al}).bool())"
                    pred_axes = u_ax

        idx_axes_t = tuple(idx_axes)
        needs_pred_index_put = (
            pred_code is not None
            and (has_indirect or len(set(idx_axes_t)) != len(idx_axes_t) or set(idx_axes_t) != set(active))
        )

        if has_indirect or needs_pred_index_put:
            self.needs_tensor_helpers = True
            full_shape = _shape_tuple_str([self.var_dim[ax] for ax in active]) if active else "()"
            idx_exprs: List[str] = []
            for ix in st.indices:
                ic, ia, _ = self._emit_expr(ix, active)
                if not ia:
                    ic_b = f"_bean_fill({ic}, {full_shape}, _dev, torch.long)"
                else:
                    ic_a = self._align(ic, ia, active)
                    ic_b = f"({ic_a}).expand({full_shape}).to(torch.long)"
                idx_exprs.append(f"({ic_b}).reshape(-1)")
            if not ra:
                vc_b = _cast_out(f"_bean_fill({rc}, {full_shape}, _dev, torch.float32)")
            else:
                vc_a = self._align(rc, ra, active)
                vc_b = _cast_out(f"({vc_a}).expand({full_shape})")
            if pred_code is not None:
                pm_v = self._fresh("_pm")
                if not pred_axes:
                    pm_b = f"_bean_fill({pred_code}, {full_shape}, _dev, torch.bool)"
                else:
                    pm_a = self._align(pred_code, pred_axes, active)
                    pm_b = f"({pm_a}).bool().expand({full_shape})"
                self.lines.append(f"    {pm_v} = ({pm_b}).reshape(-1)")
                idx_exprs = [f"({ie})[{pm_v}]" for ie in idx_exprs]
                val_flat = f"({vc_b}).reshape(-1)[{pm_v}]"
            else:
                val_flat = f"({vc_b}).reshape(-1)"
            idx_tup = "(" + ", ".join(idx_exprs) + (",)" if len(idx_exprs) == 1 else ")")
            self.lines.append(
                f"    {st.target} = {st.target}.index_put({idx_tup}, {val_flat}, accumulate={'True' if st.is_atomic else 'False'})"
            )
            return

        if st.is_atomic:
            missing_in_rhs = [ax for ax in active if ax not in ra]
            if not ra:
                self.needs_tensor_helpers = True
                scale = " * ".join(f"float({self.var_dim[ax]})" for ax in active if ax not in idx_axes_t)
                scaled = f"({rc} * {scale})" if scale else rc
                tgt_shape = _shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t]) if idx_axes_t else "()"
                val_expr = f"_bean_fill({scaled}, {tgt_shape}, _dev, {dt})"
            else:
                mult_bounds = [self.var_dim[ax] for ax in missing_in_rhs if ax not in idx_axes_t]
                sum_dims = [i for i, ax in enumerate(ra) if ax not in idx_axes_t]
                rem_axes = tuple(ax for ax in ra if ax in idx_axes_t)
                cur = rc
                if sum_dims:
                    dim_arg = str(sum_dims[0]) if len(sum_dims) == 1 else "(" + ", ".join(str(d) for d in sum_dims) + ")"
                    cur = f"({cur}).sum(dim={dim_arg})"
                if mult_bounds:
                    cur = f"({cur}) * " + " * ".join(f"float({b})" for b in mult_bounds)
                if not rem_axes:
                    self.needs_tensor_helpers = True
                    tgt_shape = _shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t]) if idx_axes_t else "()"
                    val_expr = f"_bean_fill({cur}, {tgt_shape}, _dev, {dt})"
                else:
                    cur = self._align(cur, rem_axes, idx_axes_t)
                    if len(rem_axes) < len(idx_axes_t):
                        cur = f"({cur}).expand({_shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t])})"
                    val_expr = f"({cur}).to({dt})"
            if pred_code is not None:
                self.needs_tensor_helpers = True
                pm_al = self._to_tensor(self._align(pred_code, pred_axes, idx_axes_t), idx_axes_t if pred_axes else (), "bool")
                val_expr = f"torch.where(({pm_al}).bool(), {val_expr}, torch.zeros_like({val_expr}))"
            if has_static:
                self.lines.append(f"    {st.target}[{', '.join(slice_parts)}] = {st.target}[{', '.join(slice_parts)}] + {val_expr}")
            else:
                self.lines.append(f"    {st.target} = {st.target} + {val_expr}")
            return

        # Non-atomic store
        if not ra:
            self.needs_tensor_helpers = True
            slice_shape = _shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t]) if idx_axes_t else "()"
            val_expr = _cast_out(f"_bean_fill({rc}, {slice_shape}, _dev, torch.float32)")
        else:
            aligned = self._align(rc, ra, idx_axes_t)
            if len(ra) < len(idx_axes_t):
                slice_shape = _shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t])
                val_expr = _cast_out(f"({aligned}).expand({slice_shape})") + ".clone()"
            else:
                val_expr = _cast_out(aligned)

        if pred_code is not None:
            self.needs_tensor_helpers = True
            pm_al = self._to_tensor(self._align(pred_code, pred_axes, idx_axes_t), idx_axes_t if pred_axes else (), "bool")
            tgt_ref = f"{st.target}[{', '.join(slice_parts)}]" if has_static else st.target
            if out_p.dtype in ("f8e4m3", "f8e5m2"):
                self.lines.append(
                    f"    {tgt_ref} = torch.where(({pm_al}).bool(), ({val_expr}).view(torch.uint8), ({tgt_ref}).view(torch.uint8)).view({dt})"
                )
            else:
                self.lines.append(f"    {tgt_ref} = torch.where(({pm_al}).bool(), {val_expr}, {tgt_ref})")
            return

        if st.target in self.prealloc_outs:
            if has_static:
                self.lines.append(f"    {st.target}[{', '.join(slice_parts)}] = {val_expr}")
            else:
                self.lines.append(f"    {st.target}[...] = {val_expr}")
        else:
            self.lines.append(f"    {st.target} = {val_expr}")

    def _emit_scan_fold(self, targets: List[str], sf: ScanFoldExpr, outer_axes: Tuple[str, ...]) -> None:
        minfo = self.tp.monoids[sf.node_id]
        self.var_dim[sf.var] = sf.bound
        fold_axes = outer_axes + (sf.var,)
        self.lines.append(
            f"    # tile_scan {'inclusive' if sf.inclusive else 'exclusive'} "
            f"{'reverse' if sf.reverse else 'forward'} {sf.var} in 0..{sf.bound} using {sf.monoid}"
        )
        for bst in sf.body_stmts:
            assert isinstance(bst, LetStmt)
            ec, ea, ek = self._emit_expr(bst.rhs, fold_axes)
            self.lines.append(f"    {bst.targets[0]} = {ec}")
            self.var_axes[bst.targets[0]] = ea
            self.var_kind[bst.targets[0]] = ek

        # Collect input tensors per monoid input arity
        res_exprs = sf.result.elems if isinstance(sf.result, TupleExpr) else [sf.result]
        if len(res_exprs) != minfo.input_arity:
            raise BeanCompileError(f"PyTorch tile_scan arity mismatch for {minfo.name}")

        # Fast vectorized cumsum when unconditional forward inclusive Sum scan
        if (
            minfo.components == ("Sum",)
            and sf.reset_cond is None
            and sf.inclusive
            and not sf.reverse
        ):
            rc, ra, rk = self._emit_expr(res_exprs[0], fold_axes)
            if sf.var in ra:
                d_ax = ra.index(sf.var)
                rem = tuple(ax for ax in ra if ax != sf.var)
                self.lines.append(f"    {targets[0]} = torch.cumsum({rc}, dim={d_ax})")
                if d_ax != len(ra) - 1:
                    self.lines.append(f"    {targets[0]} = {targets[0]}.movedim({d_ax}, -1)")
                self.var_axes[targets[0]] = rem + ("__vec__",)
                self.var_kind[targets[0]] = f"vec:{sf.bound}"
                return

        self.needs_tensor_helpers = True
        full_ax = outer_axes + (sf.var,)
        sh_outer = _shape_tuple_str([self.var_dim[ax] for ax in outer_axes]) if outer_axes else "()"
        sh_full = _shape_tuple_str([self.var_dim[ax] for ax in full_ax])

        in_vars: List[str] = []
        for rex in res_exprs:
            rc, ra, rk = self._emit_expr(rex, fold_axes)
            x_al = self._to_tensor(self._align(rc, ra, full_ax), full_ax if ra else (), rk)
            xv = self._fresh("_sc_x")
            self.lines.append(f"    {xv} = ({x_al}).float()")
            if len(ra) < len(full_ax):
                self.lines.append(f"    {xv} = {xv}.expand({sh_full})")
            in_vars.append(xv)

        rv = None
        if sf.reset_cond is not None:
            cc, ca, ck = self._emit_expr(sf.reset_cond, fold_axes)
            c_al = self._to_tensor(self._align(cc, ca, full_ax), full_ax if ca else (), ck)
            rv = self._fresh("_sc_rst")
            self.lines.append(f"    {rv} = ({c_al}).bool().expand({sh_full})")

        # Initialize state accumulators for every component
        state_vars: List[str] = []
        state_inits: List[str] = []
        out_lists: List[str] = []
        for comp in minfo.components:
            if comp == "Sum":
                state_inits.append("0.0")
            elif comp == "Prod":
                state_inits.append("1.0")
            elif comp == "Max":
                state_inits.append("float('-inf')")
            elif comp == "Min":
                state_inits.append("float('inf')")
            elif comp in ("LinearRecurrence", "GRNDecay"):
                state_inits.extend(["1.0", "0.0"])
            else:
                raise BeanCompileError(f"PyTorch tile_scan unsupported monoid component {comp}")
        for init_v in state_inits:
            av = self._fresh("_sc_acc")
            ol = self._fresh("_sc_out")
            self.lines.append(f"    {av} = _bean_fill({init_v}, {sh_outer}, _dev, torch.float32)")
            self.lines.append(f"    {ol} = [None] * {sf.bound}")
            state_vars.append(av)
            out_lists.append(ol)

        ti = self._fresh("_sc_t")
        rng_expr = f"range({sf.bound} - 1, -1, -1)" if sf.reverse else f"range({sf.bound})"
        self.lines.append(f"    for {ti} in {rng_expr}:")
        if rv is not None:
            for av, init_v in zip(state_vars, state_inits):
                self.lines.append(
                    f"        {av} = torch.where({rv}[..., {ti}], _bean_fill({init_v}, {sh_outer}, _dev, torch.float32), {av})"
                )
        if not sf.inclusive:
            for av, ol in zip(state_vars, out_lists):
                self.lines.append(f"        {ol}[{ti}] = {av}")
        spos = 0
        ipos = 0
        for comp in minfo.components:
            if comp == "Sum":
                av = state_vars[spos]; xv = in_vars[ipos]
                self.lines.append(f"        {av} = {av} + {xv}[..., {ti}]")
                spos += 1; ipos += 1
            elif comp == "Prod":
                av = state_vars[spos]; xv = in_vars[ipos]
                self.lines.append(f"        {av} = {av} * {xv}[..., {ti}]")
                spos += 1; ipos += 1
            elif comp == "Max":
                av = state_vars[spos]; xv = in_vars[ipos]
                self.lines.append(f"        {av} = torch.maximum({av}, {xv}[..., {ti}])")
                spos += 1; ipos += 1
            elif comp == "Min":
                av = state_vars[spos]; xv = in_vars[ipos]
                self.lines.append(f"        {av} = torch.minimum({av}, {xv}[..., {ti}])")
                spos += 1; ipos += 1
            elif comp in ("LinearRecurrence", "GRNDecay"):
                aa_v, ab_v = state_vars[spos], state_vars[spos + 1]
                xa_v, xb_v = in_vars[ipos], in_vars[ipos + 1]
                fa_v = self._fresh("_sc_a")
                fb_v = self._fresh("_sc_b")
                self.lines.append(f"        {fa_v} = {xa_v}[..., {ti}]")
                if comp == "GRNDecay":
                    self.lines.append(f"        {fb_v} = (1.0 - {fa_v}) * {xb_v}[..., {ti}]")
                else:
                    self.lines.append(f"        {fb_v} = {xb_v}[..., {ti}]")
                self.lines.append(f"        {ab_v} = {fa_v} * {ab_v} + {fb_v}")
                self.lines.append(f"        {aa_v} = {fa_v} * {aa_v}")
                spos += 2; ipos += 2
        if sf.inclusive:
            for av, ol in zip(state_vars, out_lists):
                self.lines.append(f"        {ol}[{ti}] = {av}")

        for tgt, ol in zip(targets, out_lists):
            self.lines.append(
                f"    {tgt} = torch.stack({ol}, dim=-1) if {sf.bound} > 0 else torch.empty({sh_full}, device=_dev, dtype=torch.float32)"
            )
            self.var_axes[tgt] = outer_axes + ("__vec__",)
            self.var_kind[tgt] = f"vec:{sf.bound}"

    def _emit_stmts(self, stmts: List[Stmt], active: Tuple[str, ...]) -> None:
        for st in stmts:
            if isinstance(st, ParStmt):
                self.var_dim[st.var] = st.bound
                self._emit_stmts(st.body, active + (st.var,))
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr):
                    self._emit_tile_fold(st.targets, st.rhs, active)
                elif isinstance(st.rhs, ScanFoldExpr):
                    self._emit_scan_fold(st.targets, st.rhs, active)
                else:
                    ec, ea, ek = self._emit_expr(st.rhs, active)
                    vn = st.targets[0]
                    self.lines.append(f"    {vn} = {ec}")
                    self.var_axes[vn] = ea
                    self.var_kind[vn] = ek
            elif isinstance(st, IfStmt):
                cc, ca, _ = self._emit_expr(st.cond, active)
                cv = self._fresh("_if_c")
                self.lines.append(f"    {cv} = {cc}")
                saved_axes = dict(self.var_axes)
                saved_kind = dict(self.var_kind)
                self._stmt_conds.append((cv, ca))
                try:
                    self._emit_stmts(st.then_body, active)
                finally:
                    self._stmt_conds.pop()
                    self.var_axes = dict(saved_axes)
                    self.var_kind = dict(saved_kind)
                if st.else_body:
                    nev = self._fresh("_if_nc")
                    self.lines.append(f"    {nev} = (~({cv}).bool())" if ca else f"    {nev} = (not bool({cv}))")
                    self._stmt_conds.append((nev, ca))
                    try:
                        self._emit_stmts(st.else_body, active)
                    finally:
                        self._stmt_conds.pop()
                        self.var_axes = dict(saved_axes)
                        self.var_kind = dict(saved_kind)
            elif isinstance(st, WhileTileStmt):
                # Initialize register-carried variables before the loop (persisting after loop exit!)
                carry_meta: List[Tuple[str, str]] = []
                if st.carry_inits:
                    self.needs_tensor_helpers = True
                    act_shape_s = _shape_tuple_str([self.var_dim[ax] for ax in active]) if active else None
                    for cn, ce in st.carry_inits:
                        ic, ia, ik = self._emit_expr(ce, active)
                        ck = "i32" if ik == "i32" else "f32"
                        cdt = "torch.int64" if ck == "i32" else "torch.float32"
                        if active:
                            ic_al = self._align(ic, ia, active)
                            self.lines.append(
                                f"    {cn} = torch.broadcast_to(_bean_to_tensor({ic_al}, _dev, {cdt}), {act_shape_s}).clone()"
                            )
                            self.var_axes[cn] = active
                        else:
                            self.lines.append(f"    {cn} = {ic}")
                            self.var_axes[cn] = ia
                        self.var_kind[cn] = ck
                        carry_meta.append((cn, ck))

                wt_act = self._fresh("_wt_act")
                wt_i = st.iter_var if st.iter_var is not None else self._fresh("_wt")
                self.lines.append(f"    {wt_act} = None")
                self.lines.append(f"    for {wt_i} in range({st.max_iters}):")
                body_start = len(self.lines)
                saved_axes = dict(self.var_axes)
                saved_kind = dict(self.var_kind)
                if st.iter_var is not None:
                    self.var_axes[st.iter_var] = ()
                    self.var_kind[st.iter_var] = "i32"
                pushed_cond = False
                try:
                    cc, ca, _ = self._emit_expr(st.cond, active)
                    cv = self._fresh("_wt_c")
                    self.lines.append(f"    {cv} = {cc}")
                    if ca:
                        act_ax = active if active else ca
                        c_al = self._align(cv, ca, act_ax)
                        self.lines.append(f"    {wt_act} = ({c_al}).bool() if {wt_act} is None else ({wt_act} & ({c_al}).bool())")
                        self.lines.append(f"    if not bool({wt_act}.any().item()): break")
                        self._stmt_conds.append((wt_act, act_ax))
                        pushed_cond = True
                    else:
                        self.lines.append(f"    if not bool({cv}): break")
                    self._emit_stmts(st.body, active)
                    if st.carry_updates:
                        nxt_vars: List[Tuple[str, str]] = []
                        for (cn, _), (_, ue) in zip(carry_meta, st.carry_updates):
                            uc, ua, _ = self._emit_expr(ue, active)
                            u_al = self._align(uc, ua, active) if active else uc
                            nv = self._fresh(f"_wt_nxt_{cn}_")
                            self.lines.append(f"    {nv} = {u_al}")
                            nxt_vars.append((cn, nv))
                        for cn, nv in nxt_vars:
                            if pushed_cond:
                                self.lines.append(
                                    f"    {cn} = torch.where({wt_act}, _bean_to_tensor({nv}, _dev, {cn}.dtype), {cn})"
                                )
                            elif active:
                                self.lines.append(
                                    f"    {cn} = torch.broadcast_to(_bean_to_tensor({nv}, _dev, {cn}.dtype), {cn}.shape).clone()"
                                )
                            else:
                                self.lines.append(f"    {cn} = {nv}")
                finally:
                    if pushed_cond:
                        self._stmt_conds.pop()
                    # Restore non-carry scope (carry vars were registered in saved_axes/saved_kind before loop!)
                    self.var_axes = dict(saved_axes)
                    self.var_kind = dict(saved_kind)
                for li in range(body_start, len(self.lines)):
                    self.lines[li] = "    " + self.lines[li]
            elif isinstance(st, StoreStmt):
                self._emit_store(st, active)
            else:
                raise BeanCompileError(f"PyTorch parallel emitter unsupported stmt {type(st).__name__}")

    def emit(self) -> str:
        sig_args = []
        for p in self.prog.inputs:
            if p.shape:
                sig_args.append(f"{p.name}: torch.Tensor")
            else:
                ann = "int" if p.dtype == "i32" else "float"
                sig_args.append(f"{p.name}: {ann}")
        dim_lines: List[str] = []
        bound_dims: Set[str] = set()
        first_tensor: Optional[str] = None
        for p in self.prog.inputs:
            if not p.shape:
                continue
            if first_tensor is None:
                first_tensor = p.name
            unseen: List[Tuple[int, str]] = []
            seen_here: Set[str] = set()
            for i, d in enumerate(p.shape):
                if not d.isdigit() and d not in bound_dims and d not in seen_here:
                    unseen.append((i, d))
                    seen_here.add(d)
            if not unseen:
                continue
            if len(p.shape) > 1 and len(unseen) == len(p.shape):
                dim_lines.append(f"    {', '.join(d for _, d in unseen)} = {p.name}.shape")
            else:
                for i, d in unseen:
                    dim_lines.append(f"    {d} = {p.name}.shape[{i}]")
            for _, d in unseen:
                bound_dims.add(d)

        out_only_dims: List[str] = [d for d in self.tp.dims if not d.isdigit() and d not in bound_dims]
        kw_only_args: List[str] = []
        if self.has_chunkable_fold:
            kw_only_args.append("chunk_size: int | None = None")
        for d in out_only_dims:
            kw_only_args.append(f"{d}: int = 1")
        if kw_only_args:
            sig_args.append("*, " + ", ".join(kw_only_args))

        prealloc_lines: List[str] = []
        for p in self.prog.outputs:
            if p.name in self.prealloc_outs:
                alloc_dt = "torch.int64" if p.dtype == "u32" else _TORCH_DTYPE[p.dtype]
                prealloc_lines.append(
                    f"    {p.name} = torch.zeros({_shape_tuple_str(p.shape)}, dtype={alloc_dt}, device=_dev)"
                )

        self._emit_stmts(self.prog.body, ())
        for p in self.prog.outputs:
            if p.dtype == "u32" and p.name in self.prealloc_outs:
                self.lines.append(f"    {p.name} = ({p.name} & 0xFFFFFFFF).to(torch.uint32)")

        ins_doc = ", ".join(f"{p.name}: {p.dtype}{'[' + ', '.join(p.shape) + ']' if p.shape else ''}" for p in self.prog.inputs)
        outs_doc = ", ".join(f"{p.name}: {p.dtype}[{', '.join(p.shape)}]" for p in self.prog.outputs)
        out_names = [p.name for p in self.prog.outputs]
        ret_line = f"    return {out_names[0]}" if len(out_names) == 1 else f"    return ({', '.join(out_names)})"

        header = [
            "# Auto-decompiled by Bean -> PyTorch Backend (standalone, zero Bean runtime deps)",
            f"# Program: {self.prog.name}",
            "import math",
            "import torch",
            "",
        ]
        if self.needs_tensor_helpers:
            header.extend([
                "def _bean_round(x):",
                "    if isinstance(x, torch.Tensor):",
                "        xf = x.float()",
                "        return torch.copysign(torch.floor(torch.abs(xf) + 0.5), xf)",
                "    xf = float(x)",
                "    return xf if not math.isfinite(xf) else math.copysign(math.floor(abs(xf) + 0.5), xf)",
                "",
                "def _bean_u32(x):",
                "    return (x.to(torch.int64) & 0xFFFFFFFF) if isinstance(x, torch.Tensor) else (int(x) & 0xFFFFFFFF)",
                "",
                "def _bean_popc_u32(x):",
                "    if isinstance(x, torch.Tensor):",
                "        v = x.to(torch.int64) & 0xFFFFFFFF",
                "        v = v - ((v >> 1) & 0x55555555)",
                "        v = (v & 0x33333333) + ((v >> 2) & 0x33333333)",
                "        v = (v + (v >> 4)) & 0x0F0F0F0F",
                "        return (((v * 0x01010101) & 0xFFFFFFFF) >> 24).to(torch.int64)",
                "    return bin(int(x) & 0xFFFFFFFF).count('1')",
                "",
                "def _bean_bfe_u32(x, pos, width):",
                "    if any(isinstance(t, torch.Tensor) for t in (x, pos, width)):",
                "        dev = next(t.device for t in (x, pos, width) if isinstance(t, torch.Tensor))",
                "        xt = _bean_to_tensor(x, dev, torch.int64) & 0xFFFFFFFF",
                "        pt = _bean_to_tensor(pos, dev, torch.int64) & 31",
                "        wt = torch.clamp(_bean_to_tensor(width, dev, torch.int64), 0, 32)",
                "        mask = torch.where(wt >= 32, torch.full_like(wt, 0xFFFFFFFF), (torch.ones_like(wt) << wt) - 1)",
                "        return (xt >> pt) & mask",
                "    p = int(pos) & 31",
                "    w = max(0, min(32, int(width)))",
                "    m = 0xFFFFFFFF if w >= 32 else ((1 << w) - 1)",
                "    return ((int(x) & 0xFFFFFFFF) >> p) & m",
                "",
                "def _bean_bfi_u32(dst, src, pos, width):",
                "    if any(isinstance(t, torch.Tensor) for t in (dst, src, pos, width)):",
                "        dev = next(t.device for t in (dst, src, pos, width) if isinstance(t, torch.Tensor))",
                "        dt = _bean_to_tensor(dst, dev, torch.int64) & 0xFFFFFFFF",
                "        st = _bean_to_tensor(src, dev, torch.int64) & 0xFFFFFFFF",
                "        pt = _bean_to_tensor(pos, dev, torch.int64) & 31",
                "        wt = torch.clamp(_bean_to_tensor(width, dev, torch.int64), 0, 32)",
                "        wm = torch.where(wt >= 32, torch.full_like(wt, 0xFFFFFFFF), (torch.ones_like(wt) << wt) - 1)",
                "        fm = (wm << pt) & 0xFFFFFFFF",
                "        return (dt & (~fm & 0xFFFFFFFF)) | (((st & wm) << pt) & 0xFFFFFFFF)",
                "    p = int(pos) & 31",
                "    w = max(0, min(32, int(width)))",
                "    wm = 0xFFFFFFFF if w >= 32 else ((1 << w) - 1)",
                "    fm = (wm << p) & 0xFFFFFFFF",
                "    return ((int(dst) & 0xFFFFFFFF) & (~fm & 0xFFFFFFFF)) | ((((int(src) & 0xFFFFFFFF) & wm) << p) & 0xFFFFFFFF)",
                "",
                "def _bean_fshl_u32(hi, lo, shift):",
                "    if any(isinstance(t, torch.Tensor) for t in (hi, lo, shift)):",
                "        dev = next(t.device for t in (hi, lo, shift) if isinstance(t, torch.Tensor))",
                "        ht = _bean_to_tensor(hi, dev, torch.int64) & 0xFFFFFFFF",
                "        lt = _bean_to_tensor(lo, dev, torch.int64) & 0xFFFFFFFF",
                "        st = _bean_to_tensor(shift, dev, torch.int64) & 31",
                "        hi_p = (ht << st) & 0xFFFFFFFF",
                "        lo_p = torch.where(st == 0, torch.zeros_like(lt), (lt >> (32 - st)) & 0xFFFFFFFF)",
                "        return (hi_p | lo_p) & 0xFFFFFFFF",
                "    s = int(shift) & 31",
                "    return (((((int(hi) & 0xFFFFFFFF) << 32) | (int(lo) & 0xFFFFFFFF)) << s) >> 32) & 0xFFFFFFFF",
                "",
                "def _bean_fshr_u32(hi, lo, shift):",
                "    if any(isinstance(t, torch.Tensor) for t in (hi, lo, shift)):",
                "        dev = next(t.device for t in (hi, lo, shift) if isinstance(t, torch.Tensor))",
                "        ht = _bean_to_tensor(hi, dev, torch.int64) & 0xFFFFFFFF",
                "        lt = _bean_to_tensor(lo, dev, torch.int64) & 0xFFFFFFFF",
                "        st = _bean_to_tensor(shift, dev, torch.int64) & 31",
                "        lo_p = (lt >> st) & 0xFFFFFFFF",
                "        hi_p = torch.where(st == 0, torch.zeros_like(ht), (ht << (32 - st)) & 0xFFFFFFFF)",
                "        return (hi_p | lo_p) & 0xFFFFFFFF",
                "    s = int(shift) & 31",
                "    return ((((int(hi) & 0xFFFFFFFF) << 32) | (int(lo) & 0xFFFFFFFF)) >> s) & 0xFFFFFFFF",
                "",
                "def _bean_warp_lut(val, lane, active_mask=None):",
                "    if not isinstance(val, torch.Tensor) and not isinstance(lane, torch.Tensor):",
                "        return val",
                "    dev = val.device if isinstance(val, torch.Tensor) else lane.device",
                "    val_t = val if isinstance(val, torch.Tensor) else torch.tensor(val, device=dev)",
                "    lane_t = lane.to(torch.int64) if isinstance(lane, torch.Tensor) else torch.tensor(int(lane), dtype=torch.int64, device=dev)",
                "    if val_t.ndim == 0 and lane_t.ndim == 0:",
                "        return val_t",
                "    bshape = torch.broadcast_shapes(val_t.shape, lane_t.shape)",
                "    if active_mask is not None and isinstance(active_mask, torch.Tensor):",
                "        bshape = torch.broadcast_shapes(bshape, active_mask.shape)",
                "    val_b = val_t.expand(bshape)",
                "    lane_b = lane_t.expand(bshape)",
                "    R = bshape[-1]",
                "    r_idx = torch.arange(R, device=dev, dtype=torch.int64)",
                "    wb = (r_idx // 32) * 32",
                "    src_r = wb + (lane_b & 31)",
                "    valid = src_r < R",
                "    src_clamped = src_r.clamp(0, max(0, R - 1))",
                "    if active_mask is not None:",
                "        if isinstance(active_mask, torch.Tensor):",
                "            am_b = active_mask.bool().expand(bshape)",
                "            valid = valid & torch.gather(am_b, -1, src_clamped)",
                "        else:",
                "            valid = valid & bool(active_mask)",
                "    gathered = torch.gather(val_b, -1, src_clamped)",
                "    return torch.where(valid, gathered, val_b)",
                "",
                "def _bean_e8m0_scale(e, mask=None):",
                "    et = e.to(torch.int64) & 0xFF if isinstance(e, torch.Tensor) else torch.tensor(int(e) & 0xFF, dtype=torch.int64)",
                "    if mask is not None:",
                "        m = mask.to(dtype=torch.bool) if isinstance(mask, torch.Tensor) else torch.tensor(bool(mask), device=et.device)",
                "        et_safe = torch.where(m, et, torch.full((), 127, device=et.device, dtype=torch.int64))",
                "    else:",
                "        et_safe = et",
                "    return torch.where(et_safe == 255, torch.tensor(float('nan'), device=et.device, dtype=torch.float32), torch.pow(2.0, et_safe.float() - 127.0))",
                "",
                "def _bean_decode_e2m1(code):",
                "    ct = code.to(torch.int64) & 0xF if isinstance(code, torch.Tensor) else torch.tensor(int(code) & 0xF, dtype=torch.int64)",
                "    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=ct.device, dtype=torch.float32)",
                "    return lut[ct]",
                "",
                "def _bean_encode_e2m1_rne(x):",
                "    xt = x.float() if isinstance(x, torch.Tensor) else torch.tensor(float(x), dtype=torch.float32)",
                "    sgn = torch.where(torch.signbit(xt), torch.full_like(xt, 8, dtype=torch.int32), torch.zeros_like(xt, dtype=torch.int32))",
                "    ax = torch.abs(xt)",
                "    mag = torch.where(ax <= 0.25, 0, torch.where(ax < 0.75, 1, torch.where(ax <= 1.25, 2, torch.where(ax < 1.75, 3, torch.where(ax <= 2.5, 4, torch.where(ax < 3.5, 5, torch.where(ax <= 5.0, 6, 7))))))).to(torch.int32)",
                "    return torch.where(torch.isnan(xt), torch.zeros_like(sgn), sgn | mag)",
                "",
                "def _bean_f4e2m1(x):",
                "    xt = x.float() if isinstance(x, torch.Tensor) else torch.tensor(float(x), dtype=torch.float32)",
                "    return torch.where(torch.isnan(xt), torch.tensor(float('nan'), device=xt.device, dtype=torch.float32), _bean_decode_e2m1(_bean_encode_e2m1_rne(xt)))",
                "",
                "def _bean_pack_f4e2m1x2(lo, hi):",
                "    return (_bean_encode_e2m1_rne(lo) & 0xF) | ((_bean_encode_e2m1_rne(hi) & 0xF) << 4)",
                "",
                "def _bean_quant_f4e2m1(x, s):",
                "    dev = x.device if isinstance(x, torch.Tensor) else (s.device if isinstance(s, torch.Tensor) else torch.device('cpu'))",
                "    xt = _bean_to_tensor(x, dev, torch.float32)",
                "    st = _bean_to_tensor(s, dev, torch.float32)",
                "    bad = ~(st > 0.0) | ~torch.isfinite(st) | torch.isnan(xt)",
                "    s_safe = torch.where(bad, torch.ones((), device=dev, dtype=torch.float32), st)",
                "    return torch.where(bad, torch.tensor(float('nan'), device=dev, dtype=torch.float32), _bean_decode_e2m1(_bean_encode_e2m1_rne(xt / s_safe)))",
                "",
                "def _bean_quant_i8(x, s, mask=None):",
                "    dev = x.device if isinstance(x, torch.Tensor) else (s.device if isinstance(s, torch.Tensor) else torch.device('cpu'))",
                "    xt = _bean_to_tensor(x, dev, torch.float32)",
                "    st = _bean_to_tensor(s, dev, torch.float32)",
                "    if mask is not None:",
                "        m = mask.to(device=dev, dtype=torch.bool) if isinstance(mask, torch.Tensor) else torch.tensor(bool(mask), device=dev)",
                "        xt = torch.where(m, xt, torch.zeros((), device=dev, dtype=torch.float32))",
                "        st = torch.where(m, st, torch.ones((), device=dev, dtype=torch.float32))",
                "    bad = ~(st > 0.0) | ~torch.isfinite(st) | ~torch.isfinite(xt)",
                "    s_safe = torch.where(bad, torch.ones((), device=dev, dtype=torch.float32), st)",
                "    q = torch.clamp(_bean_round(xt / s_safe), -127.0, 127.0) * s_safe",
                "    return torch.where(bad, torch.tensor(float('nan'), device=dev, dtype=torch.float32), q)",
                "",
                "def _bean_quant_f8e4m3(x, s, mask=None):",
                "    dev = x.device if isinstance(x, torch.Tensor) else (s.device if isinstance(s, torch.Tensor) else torch.device('cpu'))",
                "    xt = _bean_to_tensor(x, dev, torch.float32)",
                "    st = _bean_to_tensor(s, dev, torch.float32)",
                "    if mask is not None:",
                "        m = mask.to(device=dev, dtype=torch.bool) if isinstance(mask, torch.Tensor) else torch.tensor(bool(mask), device=dev)",
                "        xt = torch.where(m, xt, torch.zeros((), device=dev, dtype=torch.float32))",
                "        st = torch.where(m, st, torch.ones((), device=dev, dtype=torch.float32))",
                "    bad = ~(st > 0.0) | ~torch.isfinite(st) | ~torch.isfinite(xt)",
                "    s_safe = torch.where(bad, torch.ones((), device=dev, dtype=torch.float32), st)",
                "    q = torch.clamp(xt / s_safe, -448.0, 448.0).to(torch.float8_e4m3fn).float()",
                "    return torch.where(bad, torch.tensor(float('nan'), device=dev, dtype=torch.float32), q)",
                "",
                "def _bean_quant_f8e5m2(x, s, mask=None):",
                "    dev = x.device if isinstance(x, torch.Tensor) else (s.device if isinstance(s, torch.Tensor) else torch.device('cpu'))",
                "    xt = _bean_to_tensor(x, dev, torch.float32)",
                "    st = _bean_to_tensor(s, dev, torch.float32)",
                "    if mask is not None:",
                "        m = mask.to(device=dev, dtype=torch.bool) if isinstance(mask, torch.Tensor) else torch.tensor(bool(mask), device=dev)",
                "        xt = torch.where(m, xt, torch.zeros((), device=dev, dtype=torch.float32))",
                "        st = torch.where(m, st, torch.ones((), device=dev, dtype=torch.float32))",
                "    bad = ~(st > 0.0) | ~torch.isfinite(st) | ~torch.isfinite(xt)",
                "    s_safe = torch.where(bad, torch.ones((), device=dev, dtype=torch.float32), st)",
                "    q = torch.clamp(xt / s_safe, -57344.0, 57344.0).to(torch.float8_e5m2).float()",
                "    return torch.where(bad, torch.tensor(float('nan'), device=dev, dtype=torch.float32), q)",
                "",
                "def _bean_to_tensor(v, dev, dtype):",
                "    return v.to(device=dev, dtype=dtype) if isinstance(v, torch.Tensor) else torch.tensor(v, device=dev, dtype=dtype)",
                "",
                "def _bean_fill(v, shape, dev, dtype):",
                "    t = _bean_to_tensor(v, dev, dtype)",
                "    return t.expand(shape).clone() if shape else t",
                "",
                "def _bean_div_t(a, b, mask=None):",
                "    if mask is None:",
                "        return a / b",
                "    if not isinstance(mask, torch.Tensor):",
                "        return (a / b) if bool(mask) else (a * 0.0 if isinstance(a, torch.Tensor) else 0.0)",
                "    m = mask.to(dtype=torch.bool)",
                "    at = _bean_to_tensor(a, m.device, torch.float32)",
                "    bt = _bean_to_tensor(b, m.device, torch.float32)",
                "    b_safe = torch.where(m, bt, torch.ones((), device=m.device, dtype=torch.float32))",
                "    return at / b_safe",
                "",
                "def _bean_floordiv_t(a, b, mask=None):",
                "    if mask is None:",
                "        if isinstance(b, torch.Tensor):",
                "            if bool((b == 0).any().item()):",
                "                raise ZeroDivisionError('integer floor division by zero')",
                "            return torch.div(a, b, rounding_mode='floor')",
                "        if int(b) == 0:",
                "            raise ZeroDivisionError('integer floor division by zero')",
                "        return torch.div(a, int(b), rounding_mode='floor') if isinstance(a, torch.Tensor) else (int(a) // int(b))",
                "    if not isinstance(mask, torch.Tensor):",
                "        if not bool(mask):",
                "            return torch.zeros_like(a, dtype=torch.int64) if isinstance(a, torch.Tensor) else 0",
                "        return _bean_floordiv_t(a, b, None)",
                "    m = mask.to(dtype=torch.bool)",
                "    at = _bean_to_tensor(a, m.device, torch.int64)",
                "    bt = _bean_to_tensor(b, m.device, torch.int64)",
                "    if bool(((bt == 0) & m).any().item()):",
                "        raise ZeroDivisionError('integer floor division by zero')",
                "    b_safe = torch.where(m, bt, torch.ones((), device=m.device, dtype=torch.int64))",
                "    return torch.div(at, b_safe, rounding_mode='floor')",
                "",
                "def _bean_mod_t(a, b, mask=None):",
                "    if mask is None:",
                "        if isinstance(b, torch.Tensor):",
                "            if bool((b == 0).any().item()):",
                "                raise ZeroDivisionError('integer modulo by zero')",
                "            return torch.remainder(a, b)",
                "        if int(b) == 0:",
                "            raise ZeroDivisionError('integer modulo by zero')",
                "        return torch.remainder(a, int(b)) if isinstance(a, torch.Tensor) else (int(a) % int(b))",
                "    if not isinstance(mask, torch.Tensor):",
                "        if not bool(mask):",
                "            return torch.zeros_like(a, dtype=torch.int64) if isinstance(a, torch.Tensor) else 0",
                "        return _bean_mod_t(a, b, None)",
                "    m = mask.to(dtype=torch.bool)",
                "    at = _bean_to_tensor(a, m.device, torch.int64)",
                "    bt = _bean_to_tensor(b, m.device, torch.int64)",
                "    if bool(((bt == 0) & m).any().item()):",
                "        raise ZeroDivisionError('integer modulo by zero')",
                "    b_safe = torch.where(m, bt, torch.ones((), device=m.device, dtype=torch.int64))",
                "    return torch.remainder(at, b_safe)",
                "",
                "def _bean_safe_arg(x, mask, safe_val):",
                "    if mask is None:",
                "        return x",
                "    if not isinstance(mask, torch.Tensor):",
                "        return x if bool(mask) else safe_val",
                "    m = mask.to(dtype=torch.bool)",
                "    xt = _bean_to_tensor(x, m.device, torch.float32)",
                "    return torch.where(m, xt, torch.tensor(safe_val, device=m.device, dtype=torch.float32))",
                "",
                "def _bean_attach_zero_grad(out, deps):",
                "    if not torch.is_grad_enabled() or not out.is_floating_point() or not deps:",
                "        return out",
                "    z = None",
                "    for d in deps:",
                "        if isinstance(d, torch.Tensor) and d.requires_grad:",
                "            # An empty sum connects autograd without reading any skipped values.",
                "            term = d.unsqueeze(0)[:0].sum().to(device=out.device, dtype=out.dtype)",
                "            z = term if z is None else (z + term)",
                "    return (out + z) if z is not None else out",
                "",
                "def _bean_where(cond, true_fn, false_fn, dev, dtype, outer_mask=None, shape=None, c_align_fn=None, t_deps=(), f_deps=()):",
                "    if not isinstance(cond, torch.Tensor):",
                "        take_t = bool(cond)",
                "        val = true_fn(outer_mask) if take_t else false_fn(outer_mask)",
                "        t = _bean_to_tensor(val, dev, dtype)",
                "        out = t.expand(shape) if (shape is not None and t.shape != shape) else t",
                "        return _bean_attach_zero_grad(out, f_deps if take_t else t_deps)",
                "    c = cond.to(device=dev, dtype=torch.bool)",
                "    if c.ndim == 0:",
                "        take_t = bool(c.item())",
                "        val = true_fn(outer_mask) if take_t else false_fn(outer_mask)",
                "        t = _bean_to_tensor(val, dev, dtype)",
                "        out = t.expand(shape) if (shape is not None and t.shape != shape) else t",
                "        return _bean_attach_zero_grad(out, f_deps if take_t else t_deps)",
                "    if outer_mask is not None and isinstance(outer_mask, torch.Tensor):",
                "        om = outer_mask.to(device=dev, dtype=torch.bool)",
                "        mt, mf = om & c, om & (~c)",
                "    else:",
                "        mt, mf = c, ~c",
                "    c_w = c_align_fn(c) if c_align_fn is not None else c",
                "    has_t, has_f = bool(mt.any().item()), bool(mf.any().item())",
                "    if has_t and not has_f:",
                "        t = _bean_to_tensor(true_fn(mt), dev, dtype)",
                "        out = (t.expand(shape) if t.shape != shape else t) if shape is not None else t.expand(torch.broadcast_shapes(c_w.shape, t.shape))",
                "        return _bean_attach_zero_grad(out, f_deps)",
                "    if has_f and not has_t:",
                "        t = _bean_to_tensor(false_fn(mf), dev, dtype)",
                "        out = (t.expand(shape) if t.shape != shape else t) if shape is not None else t.expand(torch.broadcast_shapes(c_w.shape, t.shape))",
                "        return _bean_attach_zero_grad(out, t_deps)",
                "    if not has_t and not has_f:",
                "        out = torch.zeros(shape if shape is not None else c_w.shape, device=dev, dtype=dtype)",
                "        return _bean_attach_zero_grad(out, t_deps + f_deps)",
                "    tv = _bean_to_tensor(true_fn(mt), dev, dtype)",
                "    fv = _bean_to_tensor(false_fn(mf), dev, dtype)",
                "    out = torch.where(c_w, tv, fv)",
                "    return out.expand(shape) if (shape is not None and out.shape != shape) else out",
                "",
                "def _bean_and(lhs, rhs_fn, dev, outer_mask=None, shape=None, l_align_fn=None):",
                "    if not isinstance(lhs, torch.Tensor):",
                "        if not bool(lhs):",
                "            return torch.zeros(shape, device=dev, dtype=torch.bool) if shape is not None else False",
                "        val = rhs_fn(outer_mask)",
                "        t = _bean_to_tensor(val, dev, torch.bool)",
                "        return t.expand(shape) if (shape is not None and t.shape != shape) else t",
                "    lt = lhs.to(device=dev, dtype=torch.bool)",
                "    mt = (outer_mask.to(device=dev, dtype=torch.bool) & lt) if isinstance(outer_mask, torch.Tensor) else lt",
                "    lt_w = l_align_fn(lt) if l_align_fn is not None else lt",
                "    if not bool(mt.any().item()):",
                "        return torch.zeros(shape if shape is not None else lt_w.shape, device=dev, dtype=torch.bool)",
                "    rt = _bean_to_tensor(rhs_fn(mt), dev, torch.bool)",
                "    out = lt_w & rt",
                "    return out.expand(shape) if (shape is not None and out.shape != shape) else out",
                "",
                "def _bean_or(lhs, rhs_fn, dev, outer_mask=None, shape=None, l_align_fn=None):",
                "    if not isinstance(lhs, torch.Tensor):",
                "        if bool(lhs):",
                "            return torch.ones(shape, device=dev, dtype=torch.bool) if shape is not None else True",
                "        val = rhs_fn(outer_mask)",
                "        t = _bean_to_tensor(val, dev, torch.bool)",
                "        return t.expand(shape) if (shape is not None and t.shape != shape) else t",
                "    lt = lhs.to(device=dev, dtype=torch.bool)",
                "    mf = (outer_mask.to(device=dev, dtype=torch.bool) & (~lt)) if isinstance(outer_mask, torch.Tensor) else (~lt)",
                "    lt_w = l_align_fn(lt) if l_align_fn is not None else lt",
                "    if not bool(mf.any().item()):",
                "        return torch.ones(shape if shape is not None else lt_w.shape, device=dev, dtype=torch.bool)",
                "    rt = _bean_to_tensor(rhs_fn(mf), dev, torch.bool)",
                "    out = lt_w | rt",
                "    return out.expand(shape) if (shape is not None and out.shape != shape) else out",
                "",
            ])
        header.extend([
            "",
            f"def {self.fn_name}({', '.join(sig_args)}):",
            f'    """Bean kernel `{self.prog.name}({ins_doc}) -> ({outs_doc})`."""',
        ])
        assume_lines = _emit_assume_check_lines(self.prog.assumptions)
        dev_line = f"    _dev = {first_tensor}.device" if first_tensor else "    _dev = torch.device('cpu')"
        all_lines = header + dim_lines + assume_lines + [dev_line] + self.arange_decls + prealloc_lines + self.lines + [ret_line, ""]
        return "\n".join(all_lines)


# ============================================================================
# Part 2: Algorithmic / Stateful Bean Program -> Standalone PyTorch / Python
# ============================================================================

def _emit_alg_expr(e: Expr, tp: TypedProgram) -> str:
    if isinstance(e, NumLit):
        return repr(float(e.value))
    if isinstance(e, VarRef):
        return e.name
    if isinstance(e, IndexExpr):
        if any(ix is None for ix in e.indices):
            idxs = ", ".join(":" if ix is None else f"int({_emit_alg_expr(ix, tp)})" for ix in e.indices)
            return f"{e.tensor}[{idxs}]"
        idxs = ", ".join(f"int({_emit_alg_expr(ix, tp)})" for ix in e.indices if ix is not None)
        p = tp.input_map.get(e.tensor) or tp.state_map.get(e.tensor)
        if p is not None and p.dtype == "f8e4m3":
            return f"float(({e.tensor}.view(torch.float8_e4m3fn) if {e.tensor}.dtype == torch.uint8 else {e.tensor})[{idxs}].float().item())"
        if p is not None and p.dtype == "f8e5m2":
            return f"float(({e.tensor}.view(torch.float8_e5m2) if {e.tensor}.dtype == torch.uint8 else {e.tensor})[{idxs}].float().item())"
        return f"float({e.tensor}[{idxs}].item())"
    if isinstance(e, ContractExpr):
        l = _emit_alg_expr(e.lhs, tp)
        r = _emit_alg_expr(e.rhs, tp)
        return f"float(torch.dot(({l}).float(), ({r}).float()).item())"
    if isinstance(e, GatherExpr):
        idxs = ", ".join(f"int({_emit_alg_expr(ix, tp)})" for ix in e.indices)
        p = tp.input_map.get(e.tensor) or tp.state_map[e.tensor]
        cast = "int" if p.dtype == "i32" else "float"
        return f"{cast}({e.tensor}[{idxs}].item())"
    if isinstance(e, RandExpr):
        sd = _emit_alg_expr(e.seed, tp)
        st = _emit_alg_expr(e.stream, tp)
        sp = _emit_alg_expr(e.step, tp)
        if e.op == "rand_idx":
            assert e.bound_dim is not None
            return f"_bean_prng_idx({sd}, {st}, {sp}, {e.bound_dim})"
        return f"_bean_{e.op}({sd}, {st}, {sp})"
    if isinstance(e, SafeIdxExpr):
        return f"_bean_{e.op}({_emit_alg_expr(e.expr, tp)}, {e.bound_dim})"
    if isinstance(e, PopOpExpr):
        if e.op == "argmin":
            return f"int(torch.argmin({e.tensor}).item())"
        if e.op == "argmax":
            return f"int(torch.argmax({e.tensor}).item())"
        if e.op == "reduce_min":
            return f"float(torch.min({e.tensor}).item())"
        if e.op == "reduce_max":
            return f"float(torch.max({e.tensor}).item())"
        if e.op == "reduce_sum":
            return f"float(torch.sum({e.tensor}).item())"
        if e.op == "reduce_mean":
            return f"float(torch.mean({e.tensor}).item())"
        if e.op == "rank_of":
            assert e.arg is not None
            return f"_bean_rank_of({e.tensor}, {_emit_alg_expr(e.arg, tp)})"
        raise BeanCompileError(f"PyTorch alg emitter unsupported pop op {e.op!r}")
    if isinstance(e, OracleCallExpr):
        arg_s = _emit_alg_expr(e.arg, tp)
        return f"float(oracles[{e.oracle!r}](tuple(float(_v) for _v in ({arg_s}).detach().cpu().tolist())))"
    if isinstance(e, UnaryOp):
        a = _emit_alg_expr(e.arg, tp)
        if e.op == "-":
            return f"(-({a}))"
        if e.op == "!":
            return f"(not ({a}))"
        if e.op == "f32":
            return f"float({a})"
        if e.op == "i32":
            return f"int({a})"
        if e.op == "u32":
            return f"(int({a}) & 0xFFFFFFFF)"
        if e.op == "popc":
            return f"bin(int({a}) & 0xFFFFFFFF).count('1')"
        if e.op == "rsqrt":
            return f"(1.0 / math.sqrt({a}))"
        if e.op in ("exp", "log", "sqrt", "tanh", "sin", "cos", "erf"):
            return f"math.{e.op}({a})"
        if e.op == "abs":
            return f"abs({a})"
        if e.op == "f16":
            return f"float(torch.tensor({a}, dtype=torch.float16).float().item())"
        if e.op == "bf16":
            return f"float(torch.tensor({a}, dtype=torch.bfloat16).float().item())"
        if e.op == "f8e4m3":
            return f"float(torch.clamp(torch.tensor({a}, dtype=torch.float32), -448.0, 448.0).to(torch.float8_e4m3fn).float().item())"
        if e.op == "f8e5m2":
            return f"float(torch.clamp(torch.tensor({a}, dtype=torch.float32), -57344.0, 57344.0).to(torch.float8_e5m2).float().item())"
        raise BeanCompileError(f"PyTorch alg emitter unsupported unary op {e.op!r}")
    if isinstance(e, BitOpExpr):
        ea = [_emit_alg_expr(a, tp) for a in e.args]
        if e.op == "bfe":
            return f"_bean_alg_bfe_u32({ea[0]}, {ea[1]}, {ea[2]})"
        if e.op == "bfi":
            return f"_bean_alg_bfi_u32({ea[0]}, {ea[1]}, {ea[2]}, {ea[3]})"
        if e.op == "fshl":
            return f"_bean_alg_fshl_u32({ea[0]}, {ea[1]}, {ea[2]})"
        if e.op == "fshr":
            return f"_bean_alg_fshr_u32({ea[0]}, {ea[1]}, {ea[2]})"
        if e.op == "warp_lut":
            return f"({ea[0]})"
        raise BeanCompileError(f"PyTorch alg emitter unsupported BitOpExpr {e.op!r}")
    if isinstance(e, BinOp):
        l = _emit_alg_expr(e.lhs, tp)
        r = _emit_alg_expr(e.rhs, tp)
        if e.op == "max":
            return f"max({l}, {r})"
        if e.op == "min":
            return f"min({l}, {r})"
        if e.op == "quant_f8e4m3":
            return f"float(torch.clamp(torch.tensor(({l}) / ({r}), dtype=torch.float32), -448.0, 448.0).to(torch.float8_e4m3fn).float().item())"
        if e.op == "quant_f8e5m2":
            return f"float(torch.clamp(torch.tensor(({l}) / ({r}), dtype=torch.float32), -57344.0, 57344.0).to(torch.float8_e5m2).float().item())"
        if e.op == "floordiv":
            return f"(int({l}) // int({r}))"
        if e.op == "mod":
            return f"(int({l}) % int({r}))"
        if e.op == "&&":
            return f"(({l}) and ({r}))"
        if e.op == "||":
            return f"(({l}) or ({r}))"
        return f"(({l}) {e.op} ({r}))"
    if isinstance(e, MaskExpr):
        c = _emit_alg_expr(e.cond, tp)
        tv = _emit_alg_expr(e.true_val, tp)
        fv = _emit_alg_expr(e.false_val, tp)
        return f"(({tv}) if ({c}) else ({fv}))"
    if isinstance(e, LetExpr):
        parts = [f"({st.targets[0]} := {_emit_alg_expr(st.rhs, tp)})" for st in e.stmts]
        rc = _emit_alg_expr(e.result, tp)
        if not parts:
            return rc
        seq = ", ".join(parts + [rc])
        return f"(lambda: ({seq})[-1])()"
    raise BeanCompileError(f"PyTorch alg emitter unsupported expr {type(e).__name__}")


def _emit_algorithmic_pytorch(tp: TypedProgram, fn_name: str) -> str:
    prog = tp.program
    lines: List[str] = [
        "# Auto-decompiled by Bean -> PyTorch Algorithmic Backend (standalone, bit-exact PRNG)",
        f"# Program: {prog.name}",
        "import math",
        "import torch",
        "",
        "",
        "def _bean_prng_mix32(seed: int, stream: int, step: int) -> int:",
        "    z = ((int(seed) & 0xFFFFFFFF) ^ (((int(stream) & 0xFFFFFFFF) * 0x9E3779B9) & 0xFFFFFFFF) ^ (((int(step) & 0xFFFFFFFF) * 0x85EBCA6B) & 0xFFFFFFFF))",
        "    z = (z + 0x9E3779B9) & 0xFFFFFFFF",
        "    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF",
        "    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF",
        "    return (z ^ (z >> 16)) & 0xFFFFFFFF",
        "",
        "def _bean_rand_u01(seed: int, stream: int, step: int) -> float:",
        "    return ((_bean_prng_mix32(seed, stream, step) >> 8) + 0.5) / 16777216.0",
        "",
        "def _bean_rand_norm(seed: int, stream: int, step: int) -> float:",
        "    s2 = int(step) * 2",
        "    u1 = ((_bean_prng_mix32(seed, stream, s2) >> 8) + 0.5) / 16777216.0",
        "    u2 = ((_bean_prng_mix32(seed, stream, s2 + 1) >> 8) + 0.5) / 16777216.0",
        "    return math.sqrt(-2.0 * math.log(u1)) * math.cos(6.283185307179586 * u2)",
        "",
        "def _bean_prng_idx(seed: int, stream: int, step: int, bound: int) -> int:",
        "    return 0 if bound <= 0 else int(_bean_prng_mix32(seed, stream, step) % int(bound))",
        "",
        "def _bean_clamp_idx(idx: int, bound: int) -> int:",
        "    i = int(idx)",
        "    return 0 if bound <= 0 else (0 if i < 0 else (i if i < bound else int(bound) - 1))",
        "",
        "def _bean_wrap_idx(idx: int, bound: int) -> int:",
        "    return 0 if bound <= 0 else int(idx) % int(bound)",
        "",
        "def _bean_rank_of(t: torch.Tensor, idx: int) -> int:",
        "    i = int(idx)",
        "    v = float(t[i].item())",
        "    vals = t.detach().cpu().tolist()",
        "    return sum(1 for j, x in enumerate(vals) if x < v or (x == v and j < i))",
        "",
        "def _bean_alg_bfe_u32(x, pos, width) -> int:",
        "    p = int(pos) & 31",
        "    w = max(0, min(32, int(width)))",
        "    m = 0xFFFFFFFF if w >= 32 else ((1 << w) - 1)",
        "    return ((int(x) & 0xFFFFFFFF) >> p) & m",
        "",
        "def _bean_alg_bfi_u32(dst, src, pos, width) -> int:",
        "    p = int(pos) & 31",
        "    w = max(0, min(32, int(width)))",
        "    wm = 0xFFFFFFFF if w >= 32 else ((1 << w) - 1)",
        "    fm = (wm << p) & 0xFFFFFFFF",
        "    return ((int(dst) & 0xFFFFFFFF) & (~fm & 0xFFFFFFFF)) | ((((int(src) & 0xFFFFFFFF) & wm) << p) & 0xFFFFFFFF)",
        "",
        "def _bean_alg_fshl_u32(hi, lo, shift) -> int:",
        "    s = int(shift) & 31",
        "    return (((((int(hi) & 0xFFFFFFFF) << 32) | (int(lo) & 0xFFFFFFFF)) << s) >> 32) & 0xFFFFFFFF",
        "",
        "def _bean_alg_fshr_u32(hi, lo, shift) -> int:",
        "    s = int(shift) & 31",
        "    return ((((int(hi) & 0xFFFFFFFF) << 32) | (int(lo) & 0xFFFFFFFF)) >> s) & 0xFFFFFFFF",
        "",
        "",
    ]

    sig_args: List[str] = []
    for p in prog.inputs:
        if p.shape:
            sig_args.append(f"{p.name}: torch.Tensor")
        else:
            sig_args.append(f"{p.name}: {'int' if p.dtype == 'i32' else 'float'}")
    if prog.oracles:
        sig_args.append("oracles: dict")
    if prog.states:
        sig_args.append("init_states: dict | None = None")

    lines.append(f"def {fn_name}({', '.join(sig_args)}):")
    lines.append(f'    """Bean algorithmic program `{prog.name}`."""')

    bound_dims: Set[str] = set()
    first_tensor: Optional[str] = None
    for p in prog.inputs:
        if not p.shape:
            continue
        if first_tensor is None:
            first_tensor = p.name
        for i, d in enumerate(p.shape):
            if not d.isdigit() and d not in bound_dims:
                lines.append(f"    {d} = int({p.name}.shape[{i}])")
                bound_dims.add(d)
    lines.extend(_emit_assume_check_lines(prog.assumptions))
    lines.append(f"    _dev = {first_tensor}.device" if first_tensor else "    _dev = torch.device('cpu')")

    for p in prog.states:
        dt = _TORCH_DTYPE[p.dtype]
        sh = _shape_tuple_str(p.shape)
        lines.append(
            f"    {p.name} = (init_states[{p.name!r}].clone().to(device=_dev, dtype={dt}) "
            f"if (init_states and {p.name!r} in init_states) else torch.zeros({sh}, dtype={dt}, device=_dev))"
        )
    for p in prog.outputs:
        dt = _TORCH_DTYPE[p.dtype]
        sh = _shape_tuple_str(p.shape)
        lines.append(f"    {p.name} = torch.zeros({sh}, dtype={dt}, device=_dev)")

    def emit_body(stmts: List[Stmt], ind: int) -> None:
        pad = " " * ind
        if not stmts:
            lines.append(f"{pad}pass")
            return
        for st in stmts:
            if isinstance(st, (ForStmt, ParStmt)):
                lines.append(f"{pad}for {st.var} in range(int({st.bound})):")
                emit_body(st.body, ind + 4)
            elif isinstance(st, IfStmt):
                lines.append(f"{pad}if {_emit_alg_expr(st.cond, tp)}:")
                emit_body(st.then_body, ind + 4)
                if st.else_body:
                    lines.append(f"{pad}else:")
                    emit_body(st.else_body, ind + 4)
            elif isinstance(st, WhileTileStmt):
                for cn, ce in st.carry_inits:
                    lines.append(f"{pad}{cn} = {_emit_alg_expr(ce, tp)}")
                wt_i = st.iter_var if st.iter_var is not None else "_wt"
                lines.append(f"{pad}for {wt_i} in range({st.max_iters}):")
                lines.append(f"{pad}    if not ({_emit_alg_expr(st.cond, tp)}):")
                lines.append(f"{pad}        break")
                emit_body(st.body, ind + 4)
                if st.carry_updates:
                    tmps = [f"_wt_next_{idx_c}_{cn}" for idx_c, (cn, _) in enumerate(st.carry_updates)]
                    for tmp_n, (_, ue) in zip(tmps, st.carry_updates):
                        lines.append(f"{pad}    {tmp_n} = {_emit_alg_expr(ue, tp)}")
                    for tmp_n, (cn, _) in zip(tmps, st.carry_updates):
                        lines.append(f"{pad}    {cn} = {tmp_n}")
            elif isinstance(st, LetStmt):
                lines.append(f"{pad}{st.targets[0]} = {_emit_alg_expr(st.rhs, tp)}")
            elif isinstance(st, StoreStmt):
                idxs = ", ".join(f"int({_emit_alg_expr(ix, tp)})" for ix in st.indices)
                val_s = _emit_alg_expr(st.rhs, tp)
                if st.is_atomic:
                    lines.append(f"{pad}{st.target}[{idxs}] = {st.target}[{idxs}] + ({val_s})")
                else:
                    lines.append(f"{pad}{st.target}[{idxs}] = {val_s}")
            else:
                raise BeanCompileError(f"PyTorch alg emitter unsupported stmt {type(st).__name__}")

    emit_body(prog.body, 4)

    out_names = [p.name for p in prog.outputs]
    ret_line = f"    return {out_names[0]}" if len(out_names) == 1 else f"    return ({', '.join(out_names)})"
    lines.append(ret_line)
    lines.append("")
    return "\n".join(lines)


def _guard_v052_pytorch_unsupported(tp: TypedProgram) -> None:
    """Fail closed on v0.5.2 sparse/view/sub-K/k_gather contractions not implemented in PyTorch emitter."""
    for cid, ci in tp.contracts.items():
        if ci.is_sp24:
            raise BeanCompileError(
                f"PyTorch backend does not support 2:4 structured-sparse contraction "
                f"`contract_sp24` (node {cid!r}); use CUDA/CPU backend."
            )
        if ci.has_operand_view:
            feats: List[str] = []
            if ci.lhs_cast_dtype or ci.rhs_cast_dtype:
                feats.append("cast_view")
            if ci.lhs_block_scale or ci.rhs_block_scale:
                feats.append("block_scale")
            if ci.lhs_linear_view is not None or ci.rhs_linear_view is not None:
                feats.append("linear_view")
            raise BeanCompileError(
                f"PyTorch backend does not support v0.5.2 contraction operand views "
                f"({', '.join(feats) or 'operand_view'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_sub_k:
            feats = []
            if ci.lhs_slice_range is not None or ci.rhs_slice_range is not None:
                feats.append("slice_range")
            if ci.k_mask_pred is not None:
                feats.append("k_mask")
            raise BeanCompileError(
                f"PyTorch backend does not support v0.5.2 sub-K contraction slices/masks "
                f"({', '.join(feats) or 'sub_k'}) on node {cid!r}; use CUDA/CPU backend."
            )
        if ci.has_k_gather:
            raise BeanCompileError(
                f"PyTorch backend does not support v0.5.2 K-axis gather (`k_gather`) "
                f"on node {cid!r}; use CUDA/CPU backend."
            )

    def _scan_expr(e: Optional[Expr]) -> None:
        if e is None:
            return
        if isinstance(e, (ContractSp24Expr, BlockScaleExpr, SliceRange)):
            raise BeanCompileError(
                f"PyTorch backend does not support v0.5.2 construct {type(e).__name__} "
                f"in program {tp.program.name!r}; use CUDA/CPU backend."
            )
        if isinstance(e, IndexExpr):
            for ix in e.indices:
                _scan_expr(ix)
        elif isinstance(e, GatherExpr):
            for ix in e.indices:
                _scan_expr(ix)
        elif isinstance(e, UnaryOp):
            _scan_expr(e.arg)
        elif isinstance(e, BitOpExpr):
            for a in e.args:
                _scan_expr(a)
        elif isinstance(e, BinOp):
            _scan_expr(e.lhs)
            _scan_expr(e.rhs)
        elif isinstance(e, MaskExpr):
            _scan_expr(e.cond)
            _scan_expr(e.true_val)
            _scan_expr(e.false_val)
        elif isinstance(e, ClampExpr):
            _scan_expr(e.expr)
            _scan_expr(e.lo)
            _scan_expr(e.hi)
        elif isinstance(e, (ContractExpr, OuterExpr)):
            _scan_expr(e.lhs)
            _scan_expr(e.rhs)
        elif isinstance(e, (SafeIdxExpr, SortExpr)):
            _scan_expr(e.expr)
        elif isinstance(e, RandExpr):
            _scan_expr(e.seed)
            _scan_expr(e.stream)
            _scan_expr(e.step)
        elif isinstance(e, PopOpExpr):
            _scan_expr(e.arg)
        elif isinstance(e, OracleCallExpr):
            _scan_expr(e.arg)
        elif isinstance(e, TupleExpr):
            for el in e.elems:
                _scan_expr(el)
        elif isinstance(e, LetExpr):
            for st in e.stmts:
                _scan_expr(st.rhs)
            _scan_expr(e.result)
        elif isinstance(e, TileFoldExpr):
            for st in e.body_stmts:
                _scan_stmt(st)
            _scan_expr(e.result)
        elif isinstance(e, ScanFoldExpr):
            _scan_expr(e.reset_cond)
            for st in e.body_stmts:
                _scan_stmt(st)
            _scan_expr(e.result)

    def _scan_stmt(st: Stmt) -> None:
        if isinstance(st, LetStmt):
            _scan_expr(st.rhs)
        elif isinstance(st, StoreStmt):
            for ix in st.indices:
                _scan_expr(ix)
            _scan_expr(st.rhs)
        elif isinstance(st, (ParStmt, ForStmt)):
            for s in st.body:
                _scan_stmt(s)
        elif isinstance(st, IfStmt):
            _scan_expr(st.cond)
            for s in st.then_body:
                _scan_stmt(s)
            for s in st.else_body:
                _scan_stmt(s)
        elif isinstance(st, WhileTileStmt):
            _scan_expr(st.cond)
            for _, ce in (st.carry_inits or ()):
                _scan_expr(ce)
            for s in st.body:
                _scan_stmt(s)
            for _, ue in (st.carry_updates or ()):
                _scan_expr(ue)

    for st in tp.program.body:
        _scan_stmt(st)


def emit_pytorch(tp: TypedProgram, fn_name: Optional[str] = None) -> str:
    """Decompile/emit ANY typed `BeanProgram` to clean, standalone PyTorch Python source."""
    _guard_v052_pytorch_unsupported(tp)
    name = fn_name or tp.program.name
    if tp.program.is_algorithmic:
        return _emit_algorithmic_pytorch(tp, name)
    return _ParallelPyTorchEmitter(tp, name).emit()
