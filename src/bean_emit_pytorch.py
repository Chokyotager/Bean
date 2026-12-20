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
    BeanCompileError, BeanProgram, BinOp, ContractExpr, Expr, ForStmt,
    GatherExpr, IfStmt, IndexExpr, LetStmt, MaskExpr, NumLit, OracleCallExpr,
    Param, ParStmt, PopOpExpr, RandExpr, SafeIdxExpr, Stmt, StoreStmt,
    TileFoldExpr, TupleExpr, UnaryOp, VarRef,
)
from bean_typecheck import TypedProgram
from bean_interval import extract_fold_active_interval

_TORCH_DTYPE = {
    "f32": "torch.float32",
    "f16": "torch.float16",
    "bf16": "torch.bfloat16",
    "i32": "torch.int32",
}


def _dim_expr(d: str) -> str:
    return d if d.isdigit() else d


def _shape_tuple_str(shape: Sequence[str]) -> str:
    if len(shape) == 1:
        return f"({_dim_expr(shape[0])},)"
    return "(" + ", ".join(_dim_expr(d) for d in shape) + ")"


def _expr_has_contract(e: Expr) -> bool:
    if isinstance(e, ContractExpr):
        return True
    if isinstance(e, UnaryOp):
        return _expr_has_contract(e.arg)
    if isinstance(e, BinOp):
        return _expr_has_contract(e.lhs) or _expr_has_contract(e.rhs)
    if isinstance(e, MaskExpr):
        return _expr_has_contract(e.cond) or _expr_has_contract(e.true_val) or _expr_has_contract(e.false_val)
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
    if isinstance(st, ParStmt):
        return any(_stmt_has_contract(s) for s in st.body)
    return False


def _prog_has_contract_fold(stmts: List[Stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ParStmt) and _prog_has_contract_fold(st.body):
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

        # Pre-check which outputs need pre-allocation (static-slice, atomic, or multi-store)
        store_counts: Dict[str, int] = {p.name: 0 for p in self.prog.outputs}
        need_prealloc: Set[str] = set()

        def scan_stores(stmts: List[Stmt], par_vars: List[str]) -> None:
            for st in stmts:
                if isinstance(st, ParStmt):
                    scan_stores(st.body, par_vars + [st.var])
                elif isinstance(st, StoreStmt):
                    store_counts[st.target] = store_counts.get(st.target, 0) + 1
                    if st.is_atomic:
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

        scan_stores(self.prog.body, [])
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
        """Permute a tensor whose axes are a permutation of `tgt_axes`."""
        if src_axes == tgt_axes:
            return code
        if len(src_axes) == 2 and src_axes[0] == tgt_axes[1] and src_axes[1] == tgt_axes[0]:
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

    def _emit_index_expr(self, e: IndexExpr, active: Tuple[str, ...]) -> Tuple[str, Tuple[str, ...], str]:
        # Case 1: Indexing a local vector-valued variable (from OnlineSoftmax(D) / SumVec(D))
        if e.tensor in self.var_kind and self.var_kind[e.tensor].startswith("vec:"):
            base_axes = self.var_axes[e.tensor]  # outer_axes_subset + ("__vec__",)
            ix0 = e.indices[0]
            if isinstance(ix0, VarRef) and ix0.name in active:
                new_axes = base_axes[:-1] + (ix0.name,)
                return (e.tensor, new_axes, "f32")
            if isinstance(ix0, NumLit):
                return (f"{e.tensor}[..., {int(ix0.value)}]", base_axes[:-1], "f32")
            ic, ia, _ = self._emit_expr(ix0, active)  # type: ignore[arg-type]
            return (f"{e.tensor}[..., {ic}.long()]", self._union_axes(base_axes[:-1], ia, active), "f32")

        param = self.tp.input_map[e.tensor]
        base = f"{e.tensor}.float()" if param.dtype in ("f16", "bf16", "f32") else f"{e.tensor}.to(torch.int64)"
        kind = "i32" if param.dtype == "i32" else "f32"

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

        # General fancy indexing (e.g., repeated loop var `X[t, t]` or dynamic tensor index)
        idx_codes: List[Tuple[str, Tuple[str, ...]]] = []
        union_ax: Tuple[str, ...] = ()
        has_trailing_slice = (e.indices[-1] is None)
        eff_indices = e.indices[:-1] if has_trailing_slice else e.indices
        for ix in eff_indices:
            assert ix is not None
            ic, ia, _ = self._emit_expr(ix, active)
            idx_codes.append((ic, ia))
            union_ax = self._union_axes(union_ax, ia, active)
        aligned_idxs = []
        for ic, ia in idx_codes:
            al = self._align(ic, ia, union_ax)
            aligned_idxs.append(f"({al}).long()" if ia else f"int({al})")
        if has_trailing_slice:
            aligned_idxs.append(":")
            out_axes = union_ax + ("__slice__",)
        else:
            out_axes = union_ax
        return (f"{base}[{', '.join(aligned_idxs)}]", out_axes, kind)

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
        assert isinstance(e.lhs, IndexExpr) and isinstance(e.rhs, IndexExpr)
        lc, la, _ = self._emit_index_expr(e.lhs, active)
        rc, ra, _ = self._emit_index_expr(e.rhs, active)
        assert la and la[-1] == "__slice__" and ra and ra[-1] == "__slice__"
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
            if e.op == "-":
                return (f"(-{ac})", aa, ak)
            if e.op == "!":
                return (f"(~{ac})" if aa else f"(not {ac})", aa, "bool")
            if e.op == "f32":
                return (f"({ac}).float()" if aa else f"float({ac})", aa, "f32")
            if e.op == "i32":
                return (f"({ac}).to(torch.int32)" if aa else f"int({ac})", aa, "i32")
            if e.op == "f16":
                t = self._to_tensor(ac, aa, ak)
                return (f"({t}).to(torch.float16).float()", aa, "f32")
            if e.op == "bf16":
                t = self._to_tensor(ac, aa, ak)
                return (f"({t}).to(torch.bfloat16).float()", aa, "f32")
            fn_map = {
                "exp": "torch.exp", "log": "torch.log", "sqrt": "torch.sqrt",
                "rsqrt": "torch.rsqrt", "tanh": "torch.tanh", "abs": "torch.abs",
                "sin": "torch.sin", "cos": "torch.cos", "erf": "torch.erf",
            }
            if e.op in fn_map:
                t = self._to_tensor(ac, aa, ak) if not aa else ac
                return (f"{fn_map[e.op]}({t})", aa, "f32")
            raise BeanCompileError(f"PyTorch emitter unsupported unary op {e.op!r}")
        if isinstance(e, BinOp):
            if e.op == "scale":
                sc, sa, _ = self._emit_expr(e.lhs, active)
                vc, va, _ = self._emit_expr(e.rhs, active)
                outer_a = self._union_axes(sa, va[:-1], active)
                sa_al = self._align(sc, sa, outer_a)
                va_al = self._align(vc, va, outer_a + ("__slice__",))
                sa_term = f"({sa_al}).unsqueeze(-1)" if outer_a else sa_al
                return (f"({sa_term} * {va_al})", outer_a + ("__slice__",), "vec")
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
            if e.op == "floordiv":
                if out_ax:
                    lt = self._to_tensor(la_al, out_ax if la else (), lk)
                    rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                    return (f"torch.div(({lt}).to(torch.int64), ({rt}).to(torch.int64), rounding_mode='floor')", out_ax, "i32")
                return (f"(int({la_al}) // int({ra_al}))", (), "i32")
            if e.op == "mod":
                if out_ax:
                    lt = self._to_tensor(la_al, out_ax if la else (), lk)
                    rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                    return (f"torch.remainder(({lt}).to(torch.int64), ({rt}).to(torch.int64))", out_ax, "i32")
                return (f"(int({la_al}) % int({ra_al}))", (), "i32")
            if e.op in ("&&", "||"):
                if not out_ax:
                    op_py = "and" if e.op == "&&" else "or"
                    return (f"(({la_al}) {op_py} ({ra_al}))", (), "bool")
                op_s = "&" if e.op == "&&" else "|"
                lt = self._to_tensor(la_al, out_ax if la else (), lk)
                rt = self._to_tensor(ra_al, out_ax if ra else (), rk)
                return (f"({lt} {op_s} {rt})", out_ax, "bool")
            if e.op in ("==", "!=", "<", "<=", ">", ">="):
                return (f"({la_al} {e.op} {ra_al})", out_ax, "bool")
            return (f"({la_al} {e.op} {ra_al})", out_ax, "f32")
        if isinstance(e, MaskExpr):
            cc, ca, ck = self._emit_expr(e.cond, active)
            tc, ta, tk = self._emit_expr(e.true_val, active)
            fc, fa, fk = self._emit_expr(e.false_val, active)
            out_ax = self._union_axes(self._union_axes(ca, ta, active), fa, active)
            ca_al = self._to_tensor(self._align(cc, ca, out_ax), out_ax if ca else (), ck)
            ta_al = self._to_tensor(self._align(tc, ta, out_ax), out_ax if ta else (), tk)
            fa_al = self._to_tensor(self._align(fc, fa, out_ax), out_ax if fa else (), fk)
            return (f"torch.where({ca_al}, {ta_al}, {fa_al})", out_ax, "f32")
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
            if isinstance(e, BinOp):
                return _count_var_uses(e.lhs, nm) + _count_var_uses(e.rhs, nm)
            if isinstance(e, MaskExpr):
                return _count_var_uses(e.cond, nm) + _count_var_uses(e.true_val, nm) + _count_var_uses(e.false_val, nm)
            if isinstance(e, TupleExpr):
                return sum(_count_var_uses(x, nm) for x in e.elems)
            return 0

        deferred_prods: Dict[str, Tuple[Expr, Expr]] = {}
        for i_st, bst in enumerate(f.body_stmts):
            assert isinstance(bst, LetStmt)
            vn = bst.targets[0]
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

        def emit_sum_reduce(expr: Expr, tgt: str) -> None:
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
            rc, ra, _ = self._emit_expr(expr, fold_axes)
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
            rc, ra, _ = self._emit_expr(expr, fold_axes)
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
                # Score independent of reduction variable: m = score, l = sum(exp(0)) = fold_len!
                out_lines.append(f"{indent}{tm} = {rc}")
                out_lines.append(f"{indent}{tl} = float({fold_len_expr})")
                res_axes[tm] = ra
                res_axes[tl] = ()
            res_kind[tm] = "f32"
            res_kind[tl] = "f32"

        if minfo.components == ("Sum",):
            emit_sum_reduce(f.result, targets[0])
        elif minfo.components == ("Max",):
            emit_max_reduce(f.result, targets[0])
        elif minfo.components == ("OnlineLSE",):
            emit_lse_reduce(f.result, targets[0], targets[1])
        elif minfo.components == ("OnlineLSE", "Sum"):
            assert isinstance(f.result, TupleExpr) and len(f.result.elems) == 2
            emit_lse_reduce(f.result.elems[0], targets[0], targets[1])
            emit_sum_reduce(f.result.elems[1], targets[2])
        elif minfo.components == ("OnlineSoftmax",):
            assert isinstance(f.result, TupleExpr) and len(f.result.elems) == 2
            sc, sa, _ = self._emit_expr(f.result.elems[0], fold_axes)
            vc, va, _ = self._emit_expr(f.result.elems[1], fold_axes)
            tm, tl, to = targets[0], targets[1], targets[2]
            if f.var not in sa:
                # Score is independent of reduction variable (scalar constant OR outer-only broadcast):
                # every element in 0..fold_len has weight exp(s - s) = 1.0 -> denominator l = fold_len!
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
                # Contract w_tmp * vec directly via torch.matmul / torch.einsum (NO [N, M, D] tensor!)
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
            raise BeanCompileError(f"PyTorch emitter unsupported monoid {minfo.name}")

        return out_lines, res_axes, res_kind

    def _emit_tile_fold(self, targets: List[str], f: TileFoldExpr, outer_axes: Tuple[str, ...]) -> None:
        minfo = self.tp.monoids[f.node_id]
        self.var_dim[f.var] = f.bound
        has_contract = any(_stmt_has_contract(s) for s in f.body_stmts) or _expr_has_contract(f.result)
        self.lines.append(f"    # tile_fold {f.var} in 0..{f.bound} using {f.monoid}")

        if not has_contract:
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
                f"                {mn} = torch.maximum(_bean_to_tensor({tm}, _dev, torch.float32), _bean_to_tensor({cm}, _dev, torch.float32))"
            )
            combine_lines.append(f"                {a1} = torch.exp({tm} - {mn})")
            combine_lines.append(f"                {a2} = torch.exp({cm} - {mn})")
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
                f"                {mn} = torch.maximum(_bean_to_tensor({tm}, _dev, torch.float32), _bean_to_tensor({cm}, _dev, torch.float32))"
            )
            combine_lines.append(f"                {a1} = torch.exp({tm} - {mn})")
            combine_lines.append(f"                {a2} = torch.exp({cm} - {mn})")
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

        # Emit both branches cleanly (with scalar-bounded symbolic interval skipping when provably valid)
        skip_plan = extract_fold_active_interval(f, minfo, self.tp, outer_axes)
        use_py_skip = (
            skip_plan is not None
            and skip_plan.runtime_full_guard is None
            and skip_plan.interval.lo.free_vars().isdisjoint(outer_axes)
            and skip_plan.interval.hi.free_vars().isdisjoint(outer_axes)
        )
        self.lines.append(f"    if {cs_var} is None or {cs_var} >= {f.bound}:")
        self.lines.extend(u_lines)
        self.lines.extend(u_post_lines)
        self.lines.append("    else:")
        if use_py_skip:
            assert skip_plan is not None
            lo_v = self._fresh("_skip_lo")
            hi_v = self._fresh("_skip_hi")
            self.lines.append(f"        {lo_v} = max(0, int({skip_plan.interval.lo.to_pyexpr()}))")
            self.lines.append(f"        {hi_v} = max(0, min({f.bound}, int({skip_plan.interval.hi.to_pyexpr()})))")
            if skip_plan.needs_nonempty_guard:
                self.lines.append(f"        if {lo_v} >= {hi_v}:")
                self.lines.append(f"            {lo_v}, {hi_v} = 0, {f.bound}")
            self.lines.append(f"        for {c0_v} in range({lo_v}, {hi_v}, {cs_var}):")
            self.lines.append(f"            {c1_v} = min({c0_v} + {cs_var}, {hi_v})")
            self.lines.append(f"            {clen_v} = {c1_v} - {c0_v}")
            self.lines.extend(c_lines)
            self.lines.append(f"            if {c0_v} == {lo_v}:")
            self.lines.extend(init_lines)
            self.lines.append("            else:")
            self.lines.extend(combine_lines)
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
        dt = _TORCH_DTYPE[out_p.dtype]
        rc, ra, rk = self._emit_expr(st.rhs, active)

        slice_parts: List[str] = []
        idx_axes: List[str] = []
        has_static = False
        for ix in st.indices:
            if isinstance(ix, VarRef) and ix.name in active:
                slice_parts.append(":")
                idx_axes.append(ix.name)
            elif isinstance(ix, NumLit):
                has_static = True
                slice_parts.append(str(int(ix.value)))
            else:
                raise BeanCompileError(f"PyTorch emitter unsupported store index {ix} on {st.target}")

        idx_axes_t = tuple(idx_axes)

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
            if has_static:
                self.lines.append(f"    {st.target}[{', '.join(slice_parts)}] = {st.target}[{', '.join(slice_parts)}] + {val_expr}")
            else:
                self.lines.append(f"    {st.target} = {st.target} + {val_expr}")
            return

        # Non-atomic store
        if not ra:
            self.needs_tensor_helpers = True
            slice_shape = _shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t]) if idx_axes_t else "()"
            val_expr = f"_bean_fill({rc}, {slice_shape}, _dev, {dt})"
        else:
            aligned = self._align(rc, ra, idx_axes_t)
            if len(ra) < len(idx_axes_t):
                slice_shape = _shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t])
                val_expr = f"({aligned}).expand({slice_shape}).to({dt}).clone()"
            else:
                val_expr = f"({aligned}).to({dt})"

        if st.target in self.prealloc_outs:
            if has_static:
                self.lines.append(f"    {st.target}[{', '.join(slice_parts)}] = {val_expr}")
            else:
                self.lines.append(f"    {st.target}[...] = {val_expr}")
        else:
            self.lines.append(f"    {st.target} = {val_expr}")

    def _emit_stmts(self, stmts: List[Stmt], active: Tuple[str, ...]) -> None:
        for st in stmts:
            if isinstance(st, ParStmt):
                self.var_dim[st.var] = st.bound
                self._emit_stmts(st.body, active + (st.var,))
            elif isinstance(st, LetStmt):
                if isinstance(st.rhs, TileFoldExpr):
                    self._emit_tile_fold(st.targets, st.rhs, active)
                else:
                    ec, ea, ek = self._emit_expr(st.rhs, active)
                    vn = st.targets[0]
                    self.lines.append(f"    {vn} = {ec}")
                    self.var_axes[vn] = ea
                    self.var_kind[vn] = ek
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
        if self.has_chunkable_fold:
            sig_args.append("*, chunk_size: int | None = None")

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

        prealloc_lines: List[str] = []
        for p in self.prog.outputs:
            if p.name in self.prealloc_outs:
                prealloc_lines.append(
                    f"    {p.name} = torch.zeros({_shape_tuple_str(p.shape)}, dtype={_TORCH_DTYPE[p.dtype]}, device=_dev)"
                )

        self._emit_stmts(self.prog.body, ())

        ins_doc = ", ".join(f"{p.name}: {p.dtype}{'[' + ', '.join(p.shape) + ']' if p.shape else ''}" for p in self.prog.inputs)
        outs_doc = ", ".join(f"{p.name}: {p.dtype}[{', '.join(p.shape)}]" for p in self.prog.outputs)
        out_names = [p.name for p in self.prog.outputs]
        ret_line = f"    return {out_names[0]}" if len(out_names) == 1 else f"    return ({', '.join(out_names)})"

        header = [
            "# Auto-decompiled by Bean -> PyTorch Backend (standalone, zero Bean runtime deps)",
            f"# Program: {self.prog.name}",
            "import torch",
            "",
        ]
        if self.needs_tensor_helpers:
            header.extend([
                "def _bean_to_tensor(v, dev, dtype):",
                "    return v.to(device=dev, dtype=dtype) if isinstance(v, torch.Tensor) else torch.tensor(v, device=dev, dtype=dtype)",
                "",
                "def _bean_fill(v, shape, dev, dtype):",
                "    t = _bean_to_tensor(v, dev, dtype)",
                "    return t.expand(shape).clone() if shape else t",
                "",
            ])
        header.extend([
            "",
            f"def {self.fn_name}({', '.join(sig_args)}):",
            f'    """Bean kernel `{self.prog.name}({ins_doc}) -> ({outs_doc})`."""',
        ])
        dev_line = f"    _dev = {first_tensor}.device" if first_tensor else "    _dev = torch.device('cpu')"
        all_lines = header + dim_lines + [dev_line] + self.arange_decls + prealloc_lines + self.lines + [ret_line, ""]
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
        if e.indices[-1] is None:
            idxs = ", ".join(_emit_alg_expr(ix, tp) for ix in e.indices[:-1] if ix is not None)
            return f"{e.tensor}[{idxs}, :]"
        idxs = ", ".join(f"int({_emit_alg_expr(ix, tp)})" for ix in e.indices if ix is not None)
        return f"float({e.tensor}[{idxs}].item())"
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
        raise BeanCompileError(f"PyTorch alg emitter unsupported unary op {e.op!r}")
    if isinstance(e, BinOp):
        l = _emit_alg_expr(e.lhs, tp)
        r = _emit_alg_expr(e.rhs, tp)
        if e.op == "max":
            return f"max({l}, {r})"
        if e.op == "min":
            return f"min({l}, {r})"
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


def emit_pytorch(tp: TypedProgram, fn_name: Optional[str] = None) -> str:
    """Decompile/emit ANY typed `BeanProgram` to clean, standalone PyTorch Python source."""
    name = fn_name or tp.program.name
    if tp.program.is_algorithmic:
        return _emit_algorithmic_pytorch(tp, name)
    return _ParallelPyTorchEmitter(tp, name).emit()
