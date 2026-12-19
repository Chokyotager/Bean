"""Readable Bean (`.bean` / `.gbean`) -> Standalone PyTorch Decompiler / Emitter.

Translates ANY typed `BeanProgram` (both parallel ML kernels AND stateful/algorithmic
programs) into clean, standalone, human-readable PyTorch Python code (`torch.*`).
  - Zero third-party dependencies in the Bean compiler itself (pure stdlib to emit).
  - Vectorizes parallel `par`, `tile_fold`, `contract`, `mask`, `scatter_add`, mixed-precision
    BF16/FP16 casts, 4D RoPE, 3D GroupNorm, FlashAttention, FLCE, RMSNorm, and arbitrary
    `.gbean` kernels into idiomatic `torch.*` tensor ops (supporting CPU/CUDA/ROCm/MPS + autograd).
  - Emits exact reproducible PyTorch/Python code for bounded stateful/algorithmic `.bean`/`.gbean`
    programs (with bit-exact counter PRNG, safe indexing, population ops, and read-only oracles).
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


# ============================================================================
# Part 1: Vectorized Parallel ML Kernel -> Idiomatic PyTorch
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
                        # Needs prealloc if any index is a static literal or non-simple expression
                        for ix in st.indices:
                            if not (isinstance(ix, VarRef) and ix.name in par_vars):
                                need_prealloc.add(st.target)
                                break
                        # Or if duplicate axis variable in indices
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

    def _ensure_arange(self, var_name: str, bound: str) -> None:
        if var_name not in self.emitted_aranges:
            self.emitted_aranges.add(var_name)
            self.arange_decls.append(f"    {var_name} = torch.arange({bound}, device=_dev, dtype=torch.int64)")

    def _align(self, code: str, src_axes: Tuple[str, ...], tgt_axes: Tuple[str, ...]) -> str:
        """Align a PyTorch tensor expression from `src_axes` to `tgt_axes` via clean permute/unsqueeze."""
        if not src_axes or src_axes == tgt_axes:
            return code
        # Ensure all src_axes are in tgt_axes
        pos_in_tgt = [tgt_axes.index(a) for a in src_axes]
        cur = code
        cur_axes = list(src_axes)
        # Permute if relative order differs
        if pos_in_tgt != sorted(pos_in_tgt):
            order = sorted(range(len(cur_axes)), key=lambda i: pos_in_tgt[i])
            perm_s = ", ".join(str(i) for i in order)
            cur = f"({cur}).permute({perm_s})"
            cur_axes = [cur_axes[i] for i in order]
        if tuple(cur_axes) == tgt_axes:
            return cur
        # Insert singleton dimensions for missing target axes
        missing = [i for i, ax in enumerate(tgt_axes) if ax not in cur_axes]
        if len(missing) == 1:
            dim_arg = -1 if missing[0] == len(tgt_axes) - 1 else missing[0]
            return f"({cur}).unsqueeze({dim_arg})" if any(c in cur for c in " +-*/") else f"{cur}.unsqueeze({dim_arg})"
        slices = [":" if ax in cur_axes else "None" for ax in tgt_axes]
        base = f"({cur})" if any(c in cur for c in " +-*/") else cur
        return f"{base}[{', '.join(slices)}]"

    def _to_tensor(self, code: str, axes: Tuple[str, ...], kind: str) -> str:
        if axes:
            return code
        dt = "torch.int64" if kind == "i32" else ("torch.bool" if kind == "bool" else "torch.float32")
        return f"torch.tensor({code}, device=_dev, dtype={dt})"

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
            base_axes = self.var_axes[e.tensor]  # outer_axes + ("__vec__",)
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

        # Fast path: all indices are distinct active loop variables or trailing `:` slice
        simple_axes: List[str] = []
        slice_parts: List[str] = []
        all_simple = True
        has_static = False
        seen_vars: Set[str] = set()
        for ix in e.indices:
            if ix is None:
                slice_parts.append(":")
                simple_axes.append("__slice__")
            elif isinstance(ix, VarRef) and ix.name in active and ix.name not in seen_vars:
                seen_vars.add(ix.name)
                slice_parts.append(":")
                simple_axes.append(ix.name)
            elif isinstance(ix, NumLit):
                has_static = True
                slice_parts.append(str(int(ix.value)))
            else:
                all_simple = False
                break

        if all_simple:
            if not has_static:
                return (base, tuple(simple_axes), kind)
            # Collapse leading `:` to `...` when cleaner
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

    def _emit_contract(self, e: ContractExpr, active: Tuple[str, ...]) -> Tuple[str, Tuple[str, ...], str]:
        assert isinstance(e.lhs, IndexExpr) and isinstance(e.rhs, IndexExpr)
        lc, la, _ = self._emit_index_expr(e.lhs, active)
        rc, ra, _ = self._emit_index_expr(e.rhs, active)
        assert la and la[-1] == "__slice__" and ra and ra[-1] == "__slice__"
        la_pre = la[:-1]
        ra_pre = ra[:-1]

        # Clean matmul fast paths (FLCE, Linear, FlashAttention QK^T)
        if len(la_pre) == 1 and len(ra_pre) == 1 and la_pre[0] != ra_pre[0]:
            return (f"torch.matmul({lc}, {rc}.transpose(-1, -2))", (la_pre[0], ra_pre[0]), "f32")
        if len(la_pre) >= 2 and len(ra_pre) >= 2 and la_pre[:-1] == ra_pre[:-1] and la_pre[-1] != ra_pre[-1]:
            return (
                f"torch.matmul({lc}, {rc}.transpose(-1, -2))",
                la_pre[:-1] + (la_pre[-1], ra_pre[-1]),
                "f32",
            )

        # General einsum fallback for arbitrary contraction index patterns
        ax_list: List[str] = []
        for ax in active:
            if ax in la_pre or ax in ra_pre:
                ax_list.append(ax)
        for ax in la_pre + ra_pre:
            if ax not in ax_list:
                ax_list.append(ax)
        letters = "abcdefghijlmnopqrstuvwxyz"
        ax_ch = {ax: letters[i] for i, ax in enumerate(ax_list)}
        sub_l = "".join(ax_ch[ax] for ax in la_pre) + "k"
        sub_r = "".join(ax_ch[ax] for ax in ra_pre) + "k"
        sub_o = "".join(ax_ch[ax] for ax in ax_list)
        return (f'torch.einsum("{sub_l},{sub_r}->{sub_o}", {lc}, {rc})', tuple(ax_list), "f32")

    def _emit_expr(self, e: Expr, active: Tuple[str, ...]) -> Tuple[str, Tuple[str, ...], str]:
        if isinstance(e, NumLit):
            return (repr(float(e.value)), (), "f32")
        if isinstance(e, VarRef):
            if e.name in self.var_dim:
                self._ensure_arange(e.name, self.var_dim[e.name])
                return (e.name, (e.name,), "i32")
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
                # va ends with "__slice__"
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
            if e.op in ("&&", "||"):
                op_s = "&" if e.op == "&&" else "|"
                return (f"({la_al} {op_s} {ra_al})", out_ax, "bool")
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

    def _emit_tile_fold(self, targets: List[str], f: TileFoldExpr, outer_axes: Tuple[str, ...]) -> None:
        minfo = self.tp.monoids[f.node_id]
        fold_axes = outer_axes + (f.var,)
        self.var_dim[f.var] = f.bound
        self.lines.append(f"    # tile_fold {f.var} in 0..{f.bound} using {f.monoid}")
        for bst in f.body_stmts:
            assert isinstance(bst, LetStmt)
            ec, ea, ek = self._emit_expr(bst.rhs, fold_axes)
            vn = bst.targets[0]
            self.lines.append(f"    {vn} = {ec}")
            self.var_axes[vn] = ea
            self.var_kind[vn] = ek

        def reduce_sum(expr: Expr, tgt: str) -> None:
            rc, ra, rk = self._emit_expr(expr, fold_axes)
            if f.var in ra:
                al = self._align(rc, ra, fold_axes)
                self.lines.append(f"    {tgt} = ({al}).sum(dim=-1)")
                self.var_axes[tgt] = outer_axes
            else:
                al = self._align(rc, ra, outer_axes)
                self.lines.append(f"    {tgt} = ({al}) * float({f.bound})")
                self.var_axes[tgt] = outer_axes if ra else ()
            self.var_kind[tgt] = "f32"

        def reduce_max(expr: Expr, tgt: str) -> None:
            rc, ra, rk = self._emit_expr(expr, fold_axes)
            if f.var in ra:
                al = self._align(rc, ra, fold_axes)
                self.lines.append(f"    {tgt} = ({al}).amax(dim=-1)")
                self.var_axes[tgt] = outer_axes
            else:
                al = self._align(rc, ra, outer_axes)
                self.lines.append(f"    {tgt} = {al}")
                self.var_axes[tgt] = outer_axes if ra else ()
            self.var_kind[tgt] = "f32"

        def reduce_lse(expr: Expr, tm: str, tl: str) -> None:
            rc, ra, rk = self._emit_expr(expr, fold_axes)
            if f.var in ra:
                al = self._align(rc, ra, fold_axes)
                tmp = self._fresh("_lse_x")
                self.lines.append(f"    {tmp} = {al}")
                self.lines.append(f"    {tm} = {tmp}.amax(dim=-1)")
                self.lines.append(f"    {tl} = torch.exp({tmp} - {tm}.unsqueeze(-1)).sum(dim=-1)")
                self.var_axes[tm] = outer_axes
                self.var_axes[tl] = outer_axes
            else:
                al = self._align(rc, ra, outer_axes)
                self.lines.append(f"    {tm} = {al}")
                self.lines.append(f"    {tl} = torch.full_like({tm}, float({f.bound}))" if ra else f"    {tl} = float({f.bound})")
                self.var_axes[tm] = outer_axes if ra else ()
                self.var_axes[tl] = outer_axes if ra else ()
            self.var_kind[tm] = "f32"
            self.var_kind[tl] = "f32"

        if minfo.components == ("Sum",):
            reduce_sum(f.result, targets[0])
        elif minfo.components == ("Max",):
            reduce_max(f.result, targets[0])
        elif minfo.components == ("OnlineLSE",):
            reduce_lse(f.result, targets[0], targets[1])
        elif minfo.components == ("OnlineLSE", "Sum"):
            assert isinstance(f.result, TupleExpr) and len(f.result.elems) == 2
            reduce_lse(f.result.elems[0], targets[0], targets[1])
            reduce_sum(f.result.elems[1], targets[2])
        elif minfo.components == ("OnlineSoftmax",):
            assert isinstance(f.result, TupleExpr) and len(f.result.elems) == 2
            sc, sa, _ = self._emit_expr(f.result.elems[0], fold_axes)
            vc, va, _ = self._emit_expr(f.result.elems[1], fold_axes)
            tm, tl, to = targets[0], targets[1], targets[2]
            s_tmp = self._fresh("_sm_s")
            w_tmp = self._fresh("_sm_w")
            s_al = self._align(sc, sa, fold_axes) if f.var in sa else self._align(sc, sa, outer_axes) + ".unsqueeze(-1)"
            v_al = self._align(vc, va, fold_axes + ("__slice__",))
            self.lines.append(f"    {s_tmp} = {s_al}")
            self.lines.append(f"    {tm} = {s_tmp}.amax(dim=-1)")
            self.lines.append(f"    {w_tmp} = torch.exp({s_tmp} - {tm}.unsqueeze(-1))")
            self.lines.append(f"    {tl} = {w_tmp}.sum(dim=-1)")
            self.lines.append(f"    {to} = ({w_tmp}.unsqueeze(-1) * {v_al}).sum(dim=-2)")
            self.var_axes[tm] = outer_axes
            self.var_axes[tl] = outer_axes
            self.var_axes[to] = outer_axes + ("__vec__",)
            self.var_kind[tm] = "f32"
            self.var_kind[tl] = "f32"
            self.var_kind[to] = f"vec:{minfo.vec_dim}"
        elif minfo.components == ("SumVec",):
            vc, va, _ = self._emit_expr(f.result, fold_axes)
            v_al = self._align(vc, va, fold_axes + ("__slice__",))
            tgt = targets[0]
            self.lines.append(f"    {tgt} = ({v_al}).sum(dim=-2)")
            self.var_axes[tgt] = outer_axes + ("__vec__",)
            self.var_kind[tgt] = f"vec:{minfo.vec_dim}"
        else:
            raise BeanCompileError(f"PyTorch emitter unsupported monoid {minfo.name}")

    def _emit_store(self, st: StoreStmt, active: Tuple[str, ...]) -> None:
        out_p = self.tp.output_map[st.target]
        dt = _TORCH_DTYPE[out_p.dtype]
        rc, ra, rk = self._emit_expr(st.rhs, active)

        # Build index axes and static slices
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
            # Reduce rhs over all active par axes NOT indexed by this output!
            # First align rhs to full `active` (scaling by missing active dims if rhs doesn't depend on them)
            full_rc = self._align(rc, ra, active) if ra else self._to_tensor(rc, (), rk)
            reduce_dims = [i for i, ax in enumerate(active) if ax not in idx_axes_t]
            missing_in_rhs = [ax for ax in active if ax not in ra]
            if not ra:
                scale = " * ".join(f"float({self.var_dim[ax]})" for ax in active if ax not in idx_axes_t)
                val_expr = f"({full_rc} * {scale})" if scale else full_rc
                if idx_axes_t:
                    tgt_shape = _shape_tuple_str([self.var_dim[ax] for ax in idx_axes_t])
                    val_expr = f"torch.full({tgt_shape}, {val_expr}, device=_dev, dtype={dt})"
                else:
                    val_expr = f"({val_expr}).to({dt})"
            else:
                # If rhs is missing a reduced axis, multiply by its bound; sum over axes in rhs that are reduced
                mult_bounds = [self.var_dim[ax] for ax in missing_in_rhs if ax not in idx_axes_t]
                sum_dims = [i for i, ax in enumerate(ra) if ax not in idx_axes_t]
                rem_axes = tuple(ax for ax in ra if ax in idx_axes_t)
                cur = rc
                if sum_dims:
                    dim_arg = str(sum_dims[0]) if len(sum_dims) == 1 else "(" + ", ".join(str(d) for d in sum_dims) + ")"
                    cur = f"({cur}).sum(dim={dim_arg})"
                if mult_bounds:
                    cur = f"({cur}) * " + " * ".join(f"float({b})" for b in mult_bounds)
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
            # Scalar rhs broadcast to target slice shape
            slice_shape = [self.var_dim[ax] for ax in idx_axes_t]
            val_expr = (
                f"torch.full({_shape_tuple_str(slice_shape)}, float({rc}), device=_dev, dtype={dt})"
                if slice_shape else f"torch.tensor({rc}, device=_dev, dtype={dt})"
            )
        else:
            aligned = self._align(rc, ra, idx_axes_t)
            if len(ra) < len(idx_axes_t):
                slice_shape = [self.var_dim[ax] for ax in idx_axes_t]
                val_expr = f"({aligned}).expand({_shape_tuple_str(slice_shape)}).to({dt}).clone()"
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
        # Build parameter list
        sig_args = []
        for p in self.prog.inputs:
            if p.shape:
                sig_args.append(f"{p.name}: torch.Tensor")
            else:
                ann = "int" if p.dtype == "i32" else "float"
                sig_args.append(f"{p.name}: {ann}")

        # Dimension extraction lines
        dim_lines: List[str] = []
        bound_dims: Set[str] = set()
        first_tensor: Optional[str] = None
        for p in self.prog.inputs:
            if not p.shape:
                continue
            if first_tensor is None:
                first_tensor = p.name
            unseen = [(i, d) for i, d in enumerate(p.shape) if not d.isdigit() and d not in bound_dims]
            if not unseen:
                continue
            if len(unseen) == len(p.shape):
                dim_lines.append(f"    {', '.join(d for _, d in unseen)} = {p.name}.shape")
            else:
                for i, d in unseen:
                    dim_lines.append(f"    {d} = {p.name}.shape[{i}]")
            for _, d in unseen:
                bound_dims.add(d)

        # Pre-allocate outputs that require slice/atomic/multi-store accumulation
        prealloc_lines: List[str] = []
        for p in self.prog.outputs:
            if p.name in self.prealloc_outs:
                prealloc_lines.append(
                    f"    {p.name} = torch.zeros({_shape_tuple_str(p.shape)}, dtype={_TORCH_DTYPE[p.dtype]}, device=_dev)"
                )

        # Emit body
        self._emit_stmts(self.prog.body, ())

        # Assemble clean standalone Python module
        ins_doc = ", ".join(f"{p.name}: {p.dtype}{'[' + ', '.join(p.shape) + ']' if p.shape else ''}" for p in self.prog.inputs)
        outs_doc = ", ".join(f"{p.name}: {p.dtype}[{', '.join(p.shape)}]" for p in self.prog.outputs)
        out_names = [p.name for p in self.prog.outputs]
        ret_line = f"    return {out_names[0]}" if len(out_names) == 1 else f"    return ({', '.join(out_names)})"

        header = [
            "# Auto-decompiled by Bean -> PyTorch Backend (standalone, zero Bean runtime deps)",
            f"# Program: {self.prog.name}",
            "import torch",
            "",
            "",
            f"def {self.fn_name}({', '.join(sig_args)}):",
            f'    """Bean kernel `{self.prog.name}({ins_doc}) -> ({outs_doc})`."""',
        ]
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

    # Initialize isolated mutable state tensors
    for p in prog.states:
        dt = _TORCH_DTYPE[p.dtype]
        sh = _shape_tuple_str(p.shape)
        lines.append(
            f"    {p.name} = (init_states[{p.name!r}].clone().to(device=_dev, dtype={dt}) "
            f"if (init_states and {p.name!r} in init_states) else torch.zeros({sh}, dtype={dt}, device=_dev))"
        )
    # Allocate output tensors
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
