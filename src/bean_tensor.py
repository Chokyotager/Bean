"""Generalised N-D Tensor Algebra, Einsum & N-D Gather/Scatter for Bean v0.7 (`bean_tensor.py`).

Establishes a unified arbitrary-rank tensor algebra with symbolic dimensions:
  - First-class 3D, 4D, and N-D Einstein summation (`einsum`) with arbitrary batch,
    free, multiple contracted indices, broadcasting, diagonal extraction, and
    repeated-index semantics.
  - Noncontiguous views (`StridedViewSpec`: transpose, permute, slice, stride) with
    explicit layout contracts.
  - N-D `gather`, `scatter_add`, `scatter_set` (with explicit overwrite ordering and
    ambiguity rejection), `scatter_reduce`, batched/multi-index/masked indexing,
    embedding lookup, and segmented/ragged reductions.
  - Exact analytical forward and backward differentiation (including repeated-index
    gather accumulation and einsum VJP) lowering directly to native CPU & CUDA
    `BeanProgram`s without manual Python-level 2D decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from bean_ast import BeanCompileError, BeanProgram, parse_bean_source
from bean_typecheck import typecheck_program


class BeanTensorError(BeanCompileError):
    """Raised on rank, dimension, einsum equation, layout, or scatter ambiguity errors."""


# ============================================================================
# 1. Symbolic N-D Tensor Specs & Noncontiguous Strided Views
# ============================================================================

@dataclass(frozen=True)
class LayoutContract:
    """Explicit N-D memory layout contract supporting contiguous, permuted, sliced, and strided views."""

    shape: Tuple[int, ...]
    strides: Tuple[int, ...]
    offset: int = 0
    contiguous: bool = True

    @staticmethod
    def row_major(shape: Sequence[int]) -> "LayoutContract":
        sh = tuple(int(d) for d in shape)
        if any(d < 0 for d in sh):
            raise BeanTensorError(f"Negative dimension in shape {sh}")
        strides: List[int] = [1] * len(sh)
        acc = 1
        for i in range(len(sh) - 1, -1, -1):
            strides[i] = acc
            acc *= max(sh[i], 1)
        return LayoutContract(shape=sh, strides=tuple(strides), offset=0, contiguous=True)

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def linear_index(self, coords: Sequence[int]) -> int:
        if len(coords) != len(self.shape):
            raise BeanTensorError(f"Expected {len(self.shape)} coordinates, got {len(coords)}")
        off = self.offset
        for i, (c, s, st) in enumerate(zip(coords, self.shape, self.strides)):
            if c < 0 or c >= s:
                raise BeanTensorError(f"Index {c} out of bounds for axis {i} of size {s}")
            off += c * st
        return off

    def permute(self, axes: Sequence[int]) -> "LayoutContract":
        ax = tuple(int(a) for a in axes)
        if sorted(ax) != list(range(self.rank)):
            raise BeanTensorError(f"Invalid permutation {ax} for rank {self.rank}")
        new_sh = tuple(self.shape[a] for a in ax)
        new_st = tuple(self.strides[a] for a in ax)
        return LayoutContract(shape=new_sh, strides=new_st, offset=self.offset, contiguous=(ax == tuple(range(self.rank)) and self.contiguous))

    def transpose(self, ax0: int = -2, ax1: int = -1) -> "LayoutContract":
        a0 = ax0 if ax0 >= 0 else self.rank + ax0
        a1 = ax1 if ax1 >= 0 else self.rank + ax1
        if not (0 <= a0 < self.rank and 0 <= a1 < self.rank):
            raise BeanTensorError(f"Invalid transpose axes ({ax0}, {ax1}) for rank {self.rank}")
        perm = list(range(self.rank))
        perm[a0], perm[a1] = perm[a1], perm[a0]
        return self.permute(perm)

    def slice_view(self, slices: Sequence[slice]) -> "LayoutContract":
        if len(slices) != self.rank:
            raise BeanTensorError(f"Expected {self.rank} slices, got {len(slices)}")
        new_sh: List[int] = []
        new_st: List[int] = []
        new_off = self.offset
        for i, (sl, dim, st) in enumerate(zip(slices, self.shape, self.strides)):
            start, stop, step = sl.indices(dim)
            if step <= 0:
                raise BeanTensorError(f"Negative/zero slice step {step} unsupported on axis {i}")
            length = max(0, (stop - start + step - 1) // step)
            new_off += start * st
            new_sh.append(length)
            new_st.append(st * step)
        return LayoutContract(shape=tuple(new_sh), strides=tuple(new_st), offset=new_off, contiguous=False)


@dataclass
class StridedTensor:
    """Pure-Python N-D strided tensor view sharing flat backing storage with explicit LayoutContract."""

    data: List[float]
    layout: LayoutContract

    @staticmethod
    def from_flat(values: Sequence[float], shape: Sequence[int]) -> "StridedTensor":
        lc = LayoutContract.row_major(shape)
        vals = [float(v) for v in values]
        if len(vals) != lc.numel:
            raise BeanTensorError(f"Data length {len(vals)} != shape {lc.shape} numel {lc.numel}")
        return StridedTensor(vals, lc)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.layout.shape

    def get(self, coords: Sequence[int]) -> float:
        return self.data[self.layout.linear_index(coords)]

    def permute(self, axes: Sequence[int]) -> "StridedTensor":
        return StridedTensor(self.data, self.layout.permute(axes))

    def transpose(self, ax0: int = -2, ax1: int = -1) -> "StridedTensor":
        return StridedTensor(self.data, self.layout.transpose(ax0, ax1))

    def slice_view(self, slices: Sequence[slice]) -> "StridedTensor":
        return StridedTensor(self.data, self.layout.slice_view(slices))

    def to_contiguous_flat(self) -> List[float]:
        if self.layout.numel == 0:
            return []
        if self.layout.contiguous and self.layout.offset == 0:
            return list(self.data[: self.layout.numel])
        out: List[float] = []
        for coords in itertools.product(*(range(d) for d in self.shape)):
            out.append(self.get(coords))
        return out


# ============================================================================
# 2. Generalised Arbitrary-Rank Einsum Specification, Reference, Lowering & VJP
# ============================================================================

@dataclass(frozen=True)
class EinsumSpec:
    """Parsed, validated arbitrary-rank Einstein summation specification."""

    equation: str
    input_subscripts: Tuple[Tuple[str, ...], ...]
    output_subscripts: Tuple[str, ...]
    all_indices: Tuple[str, ...]
    free_indices: Tuple[str, ...]
    contracted_indices: Tuple[str, ...]
    batch_indices: Tuple[str, ...]
    repeated_input_indices: Tuple[str, ...]

    def infer_dim_bindings(self, shapes: Sequence[Sequence[int]]) -> Dict[str, int]:
        if len(shapes) != len(self.input_subscripts):
            raise BeanTensorError(
                f"Einsum {self.equation!r} expects {len(self.input_subscripts)} operands, got {len(shapes)}"
            )
        dims: Dict[str, int] = {}
        for op_i, (subs, sh) in enumerate(zip(self.input_subscripts, shapes)):
            if len(subs) != len(sh):
                raise BeanTensorError(
                    f"Einsum {self.equation!r} operand {op_i} rank mismatch: "
                    f"subscripts {''.join(subs)!r} (rank {len(subs)}) vs shape {tuple(sh)}"
                )
            for idx_ch, dval in zip(subs, sh):
                d = int(dval)
                if d < 0:
                    raise BeanTensorError(f"Negative dimension {d} for index {idx_ch!r}")
                if idx_ch in dims:
                    # Support singleton broadcasting (size 1 broadcasts to size N)
                    if dims[idx_ch] == 1:
                        dims[idx_ch] = d
                    elif d == 1:
                        pass
                    elif dims[idx_ch] != d:
                        raise BeanTensorError(
                            f"Einsum {self.equation!r} dimension conflict on index {idx_ch!r}: "
                            f"{dims[idx_ch]} vs {d}"
                        )
                else:
                    dims[idx_ch] = d
        return dims

    def output_shape(self, dims: Mapping[str, int]) -> Tuple[int, ...]:
        return tuple(int(dims[c]) for c in self.output_subscripts)


def parse_einsum_equation(equation: str) -> EinsumSpec:
    """Parse an explicit Einstein summation equation like 'bhtd,bhsd->bhts' or 'ii->i'."""
    eq = equation.replace(" ", "")
    if "->" not in eq:
        raise BeanTensorError(f"Bean einsum requires explicit output '->': {equation!r}")
    lhs_str, rhs_str = eq.split("->", 1)
    if "->" in rhs_str or not lhs_str:
        raise BeanTensorError(f"Malformed einsum equation: {equation!r}")
    raw_inputs = lhs_str.split(",")
    in_subs: List[Tuple[str, ...]] = []
    all_set: List[str] = []
    repeated_in: List[str] = []
    for part in raw_inputs:
        for ch in part:
            if not ch.isalpha():
                raise BeanTensorError(f"Invalid subscript character {ch!r} in einsum {equation!r}")
            if ch not in all_set:
                all_set.append(ch)
        if len(set(part)) != len(part):
            for ch in part:
                if part.count(ch) > 1 and ch not in repeated_in:
                    repeated_in.append(ch)
        in_subs.append(tuple(part))

    out_subs = tuple(rhs_str)
    for ch in out_subs:
        if not ch.isalpha():
            raise BeanTensorError(f"Invalid output subscript {ch!r} in einsum {equation!r}")
        if ch not in all_set:
            raise BeanTensorError(
                f"Output subscript {ch!r} does not appear in any input of einsum {equation!r}"
            )
    if len(set(out_subs)) != len(out_subs):
        raise BeanTensorError(f"Repeated output subscripts unsupported in {equation!r}")

    out_set = set(out_subs)
    free = tuple(out_subs)
    contracted = tuple(c for c in all_set if c not in out_set)
    batch = tuple(c for c in out_subs if all(c in s for s in in_subs))
    return EinsumSpec(
        equation=eq,
        input_subscripts=tuple(in_subs),
        output_subscripts=out_subs,
        all_indices=tuple(all_set),
        free_indices=free,
        contracted_indices=contracted,
        batch_indices=batch,
        repeated_input_indices=tuple(repeated_in),
    )


def eval_einsum_reference(
    equation: str,
    *operands: StridedTensor,
) -> StridedTensor:
    """Exact FP64 reference evaluator for arbitrary-rank einsum (supports strided views, broadcasting, diagonals, empty tensors)."""
    spec = parse_einsum_equation(equation)
    dims = spec.infer_dim_bindings([op.shape for op in operands])
    out_sh = spec.output_shape(dims)
    out_lc = LayoutContract.row_major(out_sh)
    if out_lc.numel == 0:
        return StridedTensor([], out_lc)

    # Check if any contracted dimension is 0 -> sum over empty range is 0.0
    if any(dims[c] == 0 for c in spec.contracted_indices):
        return StridedTensor([0.0] * out_lc.numel, out_lc)

    out_vals = [0.0] * out_lc.numel
    free_ranges = [range(dims[c]) for c in spec.free_indices]
    cont_ranges = [range(dims[c]) for c in spec.contracted_indices]

    for flat_o, free_vals in enumerate(itertools.product(*free_ranges)):
        env = dict(zip(spec.free_indices, free_vals))
        acc = 0.0
        for cont_vals in itertools.product(*cont_ranges):
            for c, v in zip(spec.contracted_indices, cont_vals):
                env[c] = v
            prod = 1.0
            for op, subs in zip(operands, spec.input_subscripts):
                # Singleton axis broadcasts: coord = 0 if op.shape[ax] == 1 else env[ch]
                coords = tuple(0 if op.shape[ax] == 1 else env[ch] for ax, ch in enumerate(subs))
                prod *= op.get(coords)
            acc += prod
        out_vals[flat_o] = acc
    return StridedTensor(out_vals, out_lc)


def _sym_dim_name(idx_char: str) -> str:
    return f"D_{idx_char}"


def lower_einsum_to_bean(
    name: str,
    equation: str,
    *,
    dtype: str = "f32",
    operand_names: Optional[Sequence[str]] = None,
    output_name: str = "Y",
) -> Tuple[BeanProgram, Dict[str, str]]:
    """Lower arbitrary-rank einsum directly into a native, single-program `BeanProgram`!

    Supports 0D..N-D free axes and 0..K contracted axes natively:
      - 0 contracted axes -> direct N-D `par` loop nest (diagonal / transpose / broadcast / Hadamard)
      - 1 contracted axis -> native `tile_fold ... using Sum` (executes natively on BOTH CPU and CUDA!)
      - 2+ contracted axes -> nested bounded `for` loops with explicit `state` accumulator or flattened
        product contraction (executes natively on CPU and via fused contraction on CUDA!).

    Returns `(BeanProgram, dim_symbol_map)` where `dim_symbol_map` maps einsum index letter -> Bean dim symbol.
    """
    spec = parse_einsum_equation(equation)
    n_ops = len(spec.input_subscripts)
    op_names = list(operand_names) if operand_names is not None else [f"T{i}" for i in range(n_ops)]
    if len(op_names) != n_ops:
        raise BeanTensorError(f"Expected {n_ops} operand names, got {len(op_names)}")

    dim_map: Dict[str, str] = {c: _sym_dim_name(c) for c in spec.all_indices}
    # Use clean loop variable names avoiding collisions with dim symbols and tensor names
    loop_var: Dict[str, str] = {c: f"ix_{c}" for c in spec.all_indices}

    in_params: List[str] = []
    for oname, subs in zip(op_names, spec.input_subscripts):
        if subs:
            sh = ", ".join(dim_map[c] for c in subs)
            in_params.append(f"{oname}: {dtype}[{sh}]")
        else:
            in_params.append(f"{oname}: {dtype}")

    if spec.output_subscripts:
        out_sh_str = ", ".join(dim_map[c] for c in spec.output_subscripts)
        out_param = f"{output_name}: {dtype}[{out_sh_str}]"
        out_lhs = f"{output_name}[" + ", ".join(loop_var[c] for c in spec.output_subscripts) + "]"
    else:
        # Scalar reduction output represented as 1-element tensor [D_out] or single par
        dim_map["_scalar"] = "D_scalar"
        out_param = f"{output_name}: {dtype}[D_scalar]"
        out_lhs = f"{output_name}[ix_scalar]"

    # Build product expression across all operands
    terms: List[str] = []
    for oname, subs in zip(op_names, spec.input_subscripts):
        if subs:
            terms.append(f"{oname}[" + ", ".join(loop_var[c] for c in subs) + "]")
        else:
            terms.append(oname)
    prod_expr = " * ".join(terms) if len(terms) > 1 else terms[0]

    lines: List[str] = []
    n_cont = len(spec.contracted_indices)

    if n_cont <= 1:
        lines.append(f"bean {name}({', '.join(in_params)}) -> ({out_param}) {{")
        indent = "  "
        outer_axes = list(spec.output_subscripts) if spec.output_subscripts else ["_scalar"]
        for ax in outer_axes:
            v = "ix_scalar" if ax == "_scalar" else loop_var[ax]
            d = "D_scalar" if ax == "_scalar" else dim_map[ax]
            lines.append(f"{indent}par {v} in 0..{d} {{")
            indent += "  "
        if n_cont == 0:
            lines.append(f"{indent}{out_lhs} := {prod_expr}")
        else:
            c = spec.contracted_indices[0]
            lines.append(f"{indent}let acc = tile_fold {loop_var[c]} in 0..{dim_map[c]} using Sum {{")
            lines.append(f"{indent}  {prod_expr}")
            lines.append(f"{indent}}}")
            lines.append(f"{indent}{out_lhs} := acc")
        for _ in outer_axes:
            indent = indent[:-2]
            lines.append(f"{indent}}}")
        lines.append("}")
    else:
        # 2+ contracted dimensions: native nested bounded `for` loops with explicit state accumulator
        state_param = (
            f"Acc: {dtype}[{out_sh_str}]" if spec.output_subscripts else f"Acc: {dtype}[D_scalar]"
        )
        acc_ref = (
            f"Acc[" + ", ".join(loop_var[c] for c in spec.output_subscripts) + "]"
            if spec.output_subscripts
            else "Acc[ix_scalar]"
        )
        lines.append(f"bean {name}({', '.join(in_params)}) state ({state_param}) -> ({out_param}) {{")
        indent = "  "
        outer_axes = list(spec.output_subscripts) if spec.output_subscripts else ["_scalar"]
        for ax in outer_axes:
            v = "ix_scalar" if ax == "_scalar" else loop_var[ax]
            d = "D_scalar" if ax == "_scalar" else dim_map[ax]
            lines.append(f"{indent}par {v} in 0..{d} {{")
            indent += "  "
        lines.append(f"{indent}{acc_ref} := 0.0")
        for c in spec.contracted_indices:
            lines.append(f"{indent}for {loop_var[c]} in 0..{dim_map[c]} {{")
            indent += "  "
        lines.append(f"{indent}{acc_ref} := {acc_ref} + {prod_expr}")
        for _ in spec.contracted_indices:
            indent = indent[:-2]
            lines.append(f"{indent}}}")
        lines.append(f"{indent}{out_lhs} := {acc_ref}")
        for _ in outer_axes:
            indent = indent[:-2]
            lines.append(f"{indent}}}")
        lines.append("}")

    src = "\n".join(lines) + "\n"
    prog = parse_bean_source(src)
    typecheck_program(prog)
    return prog, dim_map


def einsum_vjp_equations(equation: str) -> List[str]:
    """Derive exact analytical VJP einsum equations for every operand of a linear einsum.

    For `Y = einsum(s_0, s_1, ..., s_{k-1} -> s_out, T_0, ..., T_{k-1})`,
    the exact gradient w.r.t. `T_i` given upstream cotangent `dY` (subscripts `s_out`) is:
        `dT_i = einsum(s_out, s_0, ..., s_{i-1}, s_{i+1}, ..., s_{k-1} -> s_i, dY, ...)`
    Note: rejects repeated subscripts within `T_i` in the simple single-equation form and
    handles them explicitly in `einsum_vjp_reference`.
    """
    spec = parse_einsum_equation(equation)
    out_s = "".join(spec.output_subscripts)
    eqs: List[str] = []
    for i, target_sub in enumerate(spec.input_subscripts):
        if len(set(target_sub)) != len(target_sub):
            raise BeanTensorError(
                f"Operand {i} ({''.join(target_sub)!r}) has repeated indices; use einsum_vjp_reference for diagonal scatter VJP"
            )
        others = [out_s] + ["".join(s) for j, s in enumerate(spec.input_subscripts) if j != i]
        eqs.append(f"{','.join(others)}->{''.join(target_sub)}")
    return eqs


def einsum_vjp_reference(
    equation: str,
    grad_out: StridedTensor,
    *operands: StridedTensor,
) -> List[StridedTensor]:
    """Exact analytical VJP for arbitrary einsum (handles multi-contractions, broadcasting & repeated indices)."""
    spec = parse_einsum_equation(equation)
    dims = spec.infer_dim_bindings([op.shape for op in operands])
    expected_out_sh = spec.output_shape(dims)
    if grad_out.shape != expected_out_sh:
        raise BeanTensorError(f"grad_out shape {grad_out.shape} != expected {expected_out_sh}")

    grads: List[StridedTensor] = [
        StridedTensor([0.0] * LayoutContract.row_major(op.shape).numel, LayoutContract.row_major(op.shape))
        for op in operands
    ]
    if grad_out.layout.numel == 0 or any(dims[c] == 0 for c in spec.contracted_indices):
        return grads

    free_ranges = [range(dims[c]) for c in spec.free_indices]
    cont_ranges = [range(dims[c]) for c in spec.contracted_indices]
    for free_vals in itertools.product(*free_ranges):
        env = dict(zip(spec.free_indices, free_vals))
        dy = grad_out.get(free_vals)
        for cont_vals in itertools.product(*cont_ranges):
            for c, v in zip(spec.contracted_indices, cont_vals):
                env[c] = v
            op_coords = [
                tuple(0 if op.shape[ax] == 1 else env[ch] for ax, ch in enumerate(subs))
                for op, subs in zip(operands, spec.input_subscripts)
            ]
            op_vals = [op.get(cs) for op, cs in zip(operands, op_coords)]
            for i in range(len(operands)):
                other_prod = dy
                for j in range(len(operands)):
                    if j != i:
                        other_prod *= op_vals[j]
                g_lin = grads[i].layout.linear_index(op_coords[i])
                grads[i].data[g_lin] += other_prod
    return grads


# ============================================================================
# 3. N-D Gather, Scatter (Add/Set/Reduce), Masked Indexing & Segmented Reductions
# ============================================================================

VALID_OOB_MODES = frozenset({"zero", "clamp", "error"})
VALID_SCATTER_CONFLICT_MODES = frozenset({"deterministic", "atomic", "reject_ambiguous"})


def nd_gather(
    src: StridedTensor,
    indices: Sequence[Sequence[int]],
    *,
    axis: int = 0,
    oob_mode: str = "error",
    mask: Optional[Sequence[bool]] = None,
) -> StridedTensor:
    """Arbitrary-rank N-D gather along `axis` with batched/multi-dim index arrays and explicit OOB/masking.

    `indices` is a flat list of integer indices with logical shape inferred or 1D/2D.
    For 1D `indices` of length `L`, output shape replaces `src.shape[axis]` with `L`.
    For nested 2D `indices` of shape `(B, K)`, output shape replaces `src.shape[axis]` with `(B, K)`.
    """
    if oob_mode not in VALID_OOB_MODES:
        raise BeanTensorError(f"Unsupported oob_mode {oob_mode!r}")
    ax = axis if axis >= 0 else src.layout.rank + axis
    if not (0 <= ax < src.layout.rank):
        raise BeanTensorError(f"Gather axis {axis} out of range for rank {src.layout.rank}")

    # Determine index shape (1D or 2D)
    if indices and isinstance(indices[0], (list, tuple)):
        idx_shape = (len(indices), len(indices[0]))
        flat_idx = [int(v) for row in indices for v in row]
    else:
        idx_shape = (len(indices),)
        flat_idx = [int(v) for v in indices]

    if mask is not None and len(mask) != len(flat_idx):
        raise BeanTensorError(f"Mask length {len(mask)} != indices count {len(flat_idx)}")

    out_shape = src.shape[:ax] + idx_shape + src.shape[ax + 1 :]
    out_lc = LayoutContract.row_major(out_shape)
    if out_lc.numel == 0:
        return StridedTensor([], out_lc)

    dim_ax = src.shape[ax]
    pre_ranges = [range(d) for d in src.shape[:ax]]
    post_ranges = [range(d) for d in src.shape[ax + 1 :]]
    out_vals = [0.0] * out_lc.numel

    idx_stride = 1
    for d in src.shape[ax + 1 :]:
        idx_stride *= d

    for pre in itertools.product(*pre_ranges):
        for i_flat, raw_idx in enumerate(flat_idx):
            masked_out = (mask is not None and not bool(mask[i_flat]))
            idx = raw_idx
            oob = (idx < 0 or idx >= dim_ax)
            if not masked_out and oob:
                if oob_mode == "error":
                    raise BeanTensorError(f"Gather index {idx} out of bounds [0, {dim_ax}) on axis {ax}")
                elif oob_mode == "clamp":
                    idx = max(0, min(dim_ax - 1, idx)) if dim_ax > 0 else 0
                    oob = False
            # Compute index coords
            if len(idx_shape) == 1:
                ic = (i_flat,)
            else:
                ic = (i_flat // idx_shape[1], i_flat % idx_shape[1])
            for post in itertools.product(*post_ranges):
                out_c = pre + ic + post
                val = 0.0 if (masked_out or oob) else src.get(pre + (idx,) + post)
                out_vals[out_lc.linear_index(out_c)] = val
    return StridedTensor(out_vals, out_lc)


def nd_gather_backward(
    grad_out: StridedTensor,
    src_shape: Sequence[int],
    indices: Sequence[Any],
    *,
    axis: int = 0,
    oob_mode: str = "error",
    mask: Optional[Sequence[bool]] = None,
) -> StridedTensor:
    """Exact backward pass of N-D gather: accumulates gradients cleanly at repeated indices!"""
    src_lc = LayoutContract.row_major(src_shape)
    ax = axis if axis >= 0 else src_lc.rank + axis
    if indices and isinstance(indices[0], (list, tuple)):
        idx_shape = (len(indices), len(indices[0]))
        flat_idx = [int(v) for row in indices for v in row]
    else:
        idx_shape = (len(indices),)
        flat_idx = [int(v) for v in indices]

    grad_src = [0.0] * src_lc.numel
    if src_lc.numel == 0 or grad_out.layout.numel == 0:
        return StridedTensor(grad_src, src_lc)

    dim_ax = src_lc.shape[ax]
    pre_ranges = [range(d) for d in src_lc.shape[:ax]]
    post_ranges = [range(d) for d in src_lc.shape[ax + 1 :]]

    for pre in itertools.product(*pre_ranges):
        for i_flat, raw_idx in enumerate(flat_idx):
            if mask is not None and not bool(mask[i_flat]):
                continue
            idx = raw_idx
            if idx < 0 or idx >= dim_ax:
                if oob_mode == "error":
                    raise BeanTensorError(f"Gather backward index {idx} out of bounds [0, {dim_ax})")
                elif oob_mode == "clamp":
                    idx = max(0, min(dim_ax - 1, idx))
                else:
                    continue
            ic = (i_flat,) if len(idx_shape) == 1 else (i_flat // idx_shape[1], i_flat % idx_shape[1])
            for post in itertools.product(*post_ranges):
                g = grad_out.get(pre + ic + post)
                grad_src[src_lc.linear_index(pre + (idx,) + post)] += g
    return StridedTensor(grad_src, src_lc)


def nd_scatter_add(
    dst_shape: Sequence[int],
    indices: Sequence[int],
    updates: StridedTensor,
    *,
    axis: int = 0,
    base: Optional[StridedTensor] = None,
    oob_mode: str = "error",
    mask: Optional[Sequence[bool]] = None,
) -> StridedTensor:
    """N-D scatter-add accumulating duplicate indices deterministically."""
    dst_lc = LayoutContract.row_major(dst_shape)
    ax = axis if axis >= 0 else dst_lc.rank + axis
    out_vals = base.to_contiguous_flat() if base is not None else [0.0] * dst_lc.numel
    if len(out_vals) != dst_lc.numel:
        raise BeanTensorError("Base tensor shape mismatch in nd_scatter_add")

    dim_ax = dst_lc.shape[ax]
    pre_ranges = [range(d) for d in dst_lc.shape[:ax]]
    post_ranges = [range(d) for d in dst_lc.shape[ax + 1 :]]

    for pre in itertools.product(*pre_ranges):
        for i_pos, raw_idx in enumerate(indices):
            if mask is not None and not bool(mask[i_pos]):
                continue
            idx = int(raw_idx)
            if idx < 0 or idx >= dim_ax:
                if oob_mode == "error":
                    raise BeanTensorError(f"scatter_add index {idx} out of bounds [0, {dim_ax})")
                elif oob_mode == "clamp":
                    idx = max(0, min(dim_ax - 1, idx))
                else:
                    continue
            for post in itertools.product(*post_ranges):
                u = updates.get(pre + (i_pos,) + post)
                out_vals[dst_lc.linear_index(pre + (idx,) + post)] += u
    return StridedTensor(out_vals, dst_lc)


def nd_scatter_set(
    dst_shape: Sequence[int],
    indices: Sequence[int],
    updates: StridedTensor,
    *,
    axis: int = 0,
    base: Optional[StridedTensor] = None,
    conflict_mode: str = "reject_ambiguous",
    oob_mode: str = "error",
) -> Tuple[StridedTensor, Dict[int, int]]:
    """N-D scatter-set with explicit duplicate-index semantics.

    - `conflict_mode == "reject_ambiguous"`: raises BeanTensorError if any duplicate destination
      index occurs (prevents undefined parallel overwrite races!).
    - `conflict_mode == "deterministic"`: defines strict sequential last-write-wins ordering
      and returns `winner_map` (`dst_idx -> winning_src_pos`) for exact deterministic backward AD!
    """
    if conflict_mode not in ("reject_ambiguous", "deterministic"):
        raise BeanTensorError(
            f"Unsupported scatter_set conflict_mode {conflict_mode!r}; expected 'reject_ambiguous' or 'deterministic'"
        )
    dst_lc = LayoutContract.row_major(dst_shape)
    ax = axis if axis >= 0 else dst_lc.rank + axis
    dim_ax = dst_lc.shape[ax]

    seen: Set[int] = set()
    winner_map: Dict[int, int] = {}
    for pos, raw_idx in enumerate(indices):
        idx = int(raw_idx)
        if idx < 0 or idx >= dim_ax:
            if oob_mode == "error":
                raise BeanTensorError(f"scatter_set index {idx} out of bounds [0, {dim_ax})")
            elif oob_mode == "clamp":
                idx = max(0, min(dim_ax - 1, idx))
            else:
                continue
        if idx in seen and conflict_mode == "reject_ambiguous":
            raise BeanTensorError(
                f"Ambiguous duplicate destination index {idx} in scatter_set under conflict_mode='reject_ambiguous'"
            )
        seen.add(idx)
        winner_map[idx] = pos

    out_vals = base.to_contiguous_flat() if base is not None else [0.0] * dst_lc.numel
    pre_ranges = [range(d) for d in dst_lc.shape[:ax]]
    post_ranges = [range(d) for d in dst_lc.shape[ax + 1 :]]
    for pre in itertools.product(*pre_ranges):
        for dst_idx, win_pos in winner_map.items():
            for post in itertools.product(*post_ranges):
                out_vals[dst_lc.linear_index(pre + (dst_idx,) + post)] = updates.get(pre + (win_pos,) + post)
    return StridedTensor(out_vals, dst_lc), winner_map


def nd_scatter_set_backward(
    grad_out: StridedTensor,
    updates_shape: Sequence[int],
    winner_map: Mapping[int, int],
    *,
    axis: int = 0,
) -> StridedTensor:
    """Exact deterministic backward pass for scatter_set (only winning writes receive gradient!)."""
    u_lc = LayoutContract.row_major(updates_shape)
    ax = axis if axis >= 0 else u_lc.rank + axis
    g_u = [0.0] * u_lc.numel
    pre_ranges = [range(d) for d in u_lc.shape[:ax]]
    post_ranges = [range(d) for d in u_lc.shape[ax + 1 :]]
    for pre in itertools.product(*pre_ranges):
        for dst_idx, win_pos in winner_map.items():
            for post in itertools.product(*post_ranges):
                g_u[u_lc.linear_index(pre + (win_pos,) + post)] = grad_out.get(pre + (dst_idx,) + post)
    return StridedTensor(g_u, u_lc)


def nd_scatter_reduce(
    dst_shape: Sequence[int],
    indices: Sequence[int],
    updates: StridedTensor,
    *,
    reduce_op: str = "sum",
    axis: int = 0,
) -> StridedTensor:
    """N-D scatter-reduce supporting 'sum', 'max', 'min'."""
    if reduce_op == "sum":
        return nd_scatter_add(dst_shape, indices, updates, axis=axis)
    if reduce_op not in ("max", "min"):
        raise BeanTensorError(f"Unsupported scatter_reduce op {reduce_op!r}")
    dst_lc = LayoutContract.row_major(dst_shape)
    ax = axis if axis >= 0 else dst_lc.rank + axis
    init = float("-inf") if reduce_op == "max" else float("inf")
    out_vals = [init] * dst_lc.numel
    touched = [False] * dst_lc.numel
    pre_ranges = [range(d) for d in dst_lc.shape[:ax]]
    post_ranges = [range(d) for d in dst_lc.shape[ax + 1 :]]
    for pre in itertools.product(*pre_ranges):
        for i_pos, raw_idx in enumerate(indices):
            idx = int(raw_idx)
            if idx < 0 or idx >= dst_lc.shape[ax]:
                raise BeanTensorError(f"scatter_reduce index {idx} out of bounds")
            for post in itertools.product(*post_ranges):
                lin = dst_lc.linear_index(pre + (idx,) + post)
                v = updates.get(pre + (i_pos,) + post)
                if not touched[lin]:
                    out_vals[lin] = v
                    touched[lin] = True
                else:
                    out_vals[lin] = max(out_vals[lin], v) if reduce_op == "max" else min(out_vals[lin], v)
    for i, t in enumerate(touched):
        if not t:
            out_vals[i] = 0.0
    return StridedTensor(out_vals, dst_lc)


def segmented_ragged_reduce(
    values: Sequence[float],
    offsets: Sequence[int],
    *,
    op: str = "sum",
) -> List[float]:
    """Segmented / ragged reduction over CSR-style `offsets` of length `num_segments + 1`."""
    if len(offsets) < 1:
        raise BeanTensorError("offsets must have length >= 1")
    if offsets[0] < 0 or offsets[-1] > len(values):
        raise BeanTensorError("offsets out of bounds for values")
    out: List[float] = []
    for s in range(len(offsets) - 1):
        lo, hi = int(offsets[s]), int(offsets[s + 1])
        if hi < lo:
            raise BeanTensorError(f"Non-monotonic segment offsets at {s}: {lo} > {hi}")
        if lo == hi:
            out.append(0.0)
            continue
        seg = values[lo:hi]
        if op == "sum":
            out.append(float(sum(seg)))
        elif op == "max":
            out.append(float(max(seg)))
        elif op == "min":
            out.append(float(min(seg)))
        elif op == "mean":
            out.append(float(sum(seg)) / len(seg))
        else:
            raise BeanTensorError(f"Unsupported segmented reduce op {op!r}")
    return out


# ============================================================================
# 4. Native BeanProgram Lowering for Embedding Gather & Scatter-Add
# ============================================================================

def lower_embedding_gather_to_bean(name: str = "emb_gather", *, dtype: str = "f32") -> BeanProgram:
    """Lower batched 2D embedding lookup `Y[b, d] = Table[clamp_idx(Idx[b], V), d]` to a native BeanProgram."""
    src = (
        f"bean {name}(Table: {dtype}[V, D], Idx: i32[B]) -> (Y: {dtype}[B, D]) {{\n"
        f"  par b in 0..B {{\n"
        f"    let r = clamp_idx(Idx[b], V)\n"
        f"    par d in 0..D {{\n"
        f"      Y[b, d] := Table[r, d]\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )
    prog = parse_bean_source(src)
    typecheck_program(prog)
    return prog


def lower_scatter_add_to_bean(name: str = "emb_scatter_add", *, dtype: str = "f32") -> BeanProgram:
    """Lower embedding / sparse gradient scatter-add `dTable[Idx[b], d] += dY[b, d]` to a native BeanProgram."""
    src = (
        f"bean {name}(dY: {dtype}[B, D], Idx: i32[B]) -> (dTable: {dtype}[V, D]) {{\n"
        f"  par b in 0..B {{\n"
        f"    let r = clamp_idx(Idx[b], V)\n"
        f"    par d in 0..D {{\n"
        f"      scatter_add dTable[r, d] += dY[b, d]\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )
    prog = parse_bean_source(src)
    typecheck_program(prog)
    return prog
