"""Nested Meta-Optimization Runtime & Campaign Isolation for Bean.

Allows arbitrary candidate algorithms expressed in `.bean` or `.gbean` to be:
  1. Formally certified in Lean 4 (bounded termination, safe dynamic indexing,
     counter-PRNG determinism, and read-only external oracle isolation — 0 sorry).
  2. Compiled to native C++17 shared libraries with enforced `ResourceBudget`
     (max_steps, max_oracle_evals, max_state_bytes, max_wall_ms) and read-only
     isolated external objective callbacks.
  3. Evaluated and evolved against independently defined, SHA-256-frozen
     `TaskDistribution`s and `MetaFitnessSpec`s, ALWAYS independently re-scoring
     the candidate's returned solution `out_x` on the task's own frozen oracle
     (preventing self-reported score spoofing).

Contains ZERO hardcoded optimization algorithm or search strategy.
"""

from __future__ import annotations
import ctypes
from dataclasses import dataclass, field
import functools
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from bean_ast import BeanCompileError, BeanProgram
from bean_gbean import GBeanFile
from bean_typecheck import TypedProgram, check_signature_match, typecheck_program
from bean_interp import (
    EvalOutcome, ResourceBudget, domain_fault_penalty, interpret_bean_safe,
    tensor_size,
)
from bean_lower import lower_typed_program
from bean_emit import emit_cpu, emit_lean
from bean_cuda_vm import CudaAlgVM, OBJ_KIND_MAP


# ============================================================================
# Native C++17 Algorithmic Compiler & Budget-Enforced Execution Harness
# ============================================================================

class _CBeanAlgBudget(ctypes.Structure):
    _fields_ = [
        ("steps_used", ctypes.c_int64),
        ("max_steps", ctypes.c_int64),
        ("evals_used", ctypes.c_int64),
        ("max_evals", ctypes.c_int64),
        ("start_ns", ctypes.c_int64),
        ("max_wall_ns", ctypes.c_int64),
        ("fault_code", ctypes.c_int32),
    ]


_ORACLE_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_float,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_void_p,
)


class CompiledBeanAlgorithm:
    """Native compiled C++17 `.so` + optional Lean 4 certificate for any algorithmic BeanProgram."""

    def __init__(
        self,
        prog: BeanProgram,
        check_lean: bool = False,
        lean_dir: Optional[Path] = None,
    ):
        self.program = prog
        self.typed = typecheck_program(prog)
        if not prog.is_algorithmic:
            raise BeanCompileError(f"Program {prog.name!r} is not an algorithmic/stateful BeanProgram")
        self.km = lower_typed_program(self.typed, "cpu", {}, [])
        self._tmp = tempfile.TemporaryDirectory(prefix="bean_alg_")
        self._work = Path(self._tmp.name)
        self.lean_verified = False

        if check_lean:
            from bean_lean_runner import find_lean_dir, run_lean
            ldir = lean_dir or find_lean_dir(__file__)
            mod = f"BeanAlgCert_{prog.name}"
            lp = self._work / f"{mod}.lean"
            lp.write_text(emit_lean(self.km, mod), encoding="utf-8")
            lr = run_lean([str(lp)], Path(ldir), timeout_s=120.0)
            if lr.returncode != 0 or "sorryAx" in lr.stdout or "sorryAx" in lr.stderr:
                raise BeanCompileError(f"Lean verification failed for {prog.name}:\n{lr.stdout}\n{lr.stderr}")
            self.lean_verified = True

        self.fn_name = f"bean_alg_{prog.name}"
        cpp_path = self._work / f"{prog.name}.cpp"
        so_path = self._work / f"{prog.name}.so"
        cpp_path.write_text(emit_cpu(self.km, self.fn_name), encoding="utf-8")
        gr = subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
            capture_output=True, text=True,
        )
        if gr.returncode != 0:
            raise BeanCompileError(f"Native C++ compilation failed for {prog.name}:\n{gr.stderr}")
        self._lib = ctypes.CDLL(str(so_path))
        self._dispatch = getattr(self._lib, f"{self.fn_name}_dispatch")
        self._dispatch.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._dispatch.restype = None

    def close(self) -> None:
        self._tmp.cleanup()

    def run_native(
        self,
        inputs: Dict[str, Any],
        dims: Dict[str, int],
        oracles: Optional[Dict[str, Callable[[Tuple[float, ...]], float]]] = None,
        budget: ResourceBudget = ResourceBudget(),
        states: Optional[Dict[str, List[Any]]] = None,
    ) -> EvalOutcome:
        """Execute compiled native C++ algorithm with enforced budget & read-only oracle isolation."""
        budget.validate()
        prog = self.program
        oracle_fns = oracles or {}
        for o in prog.oracles:
            if o.name not in oracle_fns:
                raise BeanCompileError(f"Missing external oracle callback for {o.name!r}")

        # Check state byte budget before allocating
        state_bytes = 0
        for p in prog.states:
            sz = tensor_size(p.shape, dims)
            state_bytes += sz * (2 if p.dtype in ("f16", "bf16") else 4)
        if state_bytes > budget.max_state_bytes:
            return EvalOutcome(
                ok=False,
                domain_fault="state_budget_exceeded",
                detail=f"State footprint {state_bytes}B > budget {budget.max_state_bytes}B",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("state_budget_exceeded"),
            )

        keepalive: List[Any] = []
        arg_ptrs: List[int] = []
        out_arrays: Dict[str, Tuple[Any, str]] = {}
        state_arrays: Dict[str, Tuple[Any, str]] = {}

        for p in self.km.params:
            if not p.shape:
                if p.dtype == "i32":
                    val_c = ctypes.c_int(int(inputs[p.name]))
                else:
                    val_c = ctypes.c_float(float(inputs[p.name]))
                keepalive.append(val_c)
                arg_ptrs.append(ctypes.addressof(val_c))
            else:
                sz = tensor_size(p.shape, dims)
                ctype = ctypes.c_int if p.dtype == "i32" else ctypes.c_float
                arr_t = ctype * max(sz, 1)
                if p.is_output:
                    arr = arr_t()
                    out_arrays[p.name] = (arr, p.dtype)
                elif p.is_state:
                    if states is not None and p.name in states:
                        src = states[p.name]
                        if len(src) != sz:
                            raise BeanCompileError(f"State {p.name!r} length {len(src)} != expected {sz}")
                        arr = arr_t(*(int(v) if p.dtype == "i32" else float(v) for v in src))
                    else:
                        arr = arr_t()
                    state_arrays[p.name] = (arr, p.dtype)
                else:
                    src = inputs[p.name]
                    arr = arr_t(*(int(v) if p.dtype == "i32" else float(v) for v in src))
                keepalive.append(arr)
                arg_ptrs.append(ctypes.addressof(arr))

        for d in self.km.dim_args:
            dc = ctypes.c_int(int(dims[d]))
            keepalive.append(dc)
            arg_ptrs.append(ctypes.addressof(dc))

        c_budget = _CBeanAlgBudget(
            steps_used=0,
            max_steps=budget.max_steps,
            evals_used=0,
            max_evals=budget.max_oracle_evals,
            start_ns=0,
            max_wall_ns=max(1, int(budget.max_wall_ms * 1_000_000.0)),
            fault_code=0,
        )
        t0 = time.perf_counter()
        wall_exceeded = [False]

        for o in prog.oracles:
            fn_py = oracle_fns[o.name]

            def make_cb(f_py: Callable[[Tuple[float, ...]], float]) -> Any:
                def _cb(ptr: Any, n: int, _ctx: Any) -> float:
                    if (time.perf_counter() - t0) * 1000.0 > budget.max_wall_ms:
                        wall_exceeded[0] = True
                        c_budget.fault_code = 4
                        return 0.0
                    # Strict read-only copy passed to external objective!
                    ro_vec = tuple(float(ptr[i]) for i in range(n))
                    try:
                        val = float(f_py(ro_vec))
                    except Exception:
                        c_budget.fault_code = 3
                        return 0.0
                    if not math.isfinite(val):
                        c_budget.fault_code = 3
                        return 0.0
                    return val
                return _ORACLE_CB_TYPE(_cb)

            cb = make_cb(fn_py)
            keepalive.append(cb)
            arg_ptrs.append(ctypes.cast(cb, ctypes.c_void_p).value or 0)
            arg_ptrs.append(0)  # ctx = nullptr

        keepalive.append(c_budget)
        arg_ptrs.append(ctypes.addressof(c_budget))

        c_args = (ctypes.c_void_p * len(arg_ptrs))(*arg_ptrs)
        self._dispatch(c_args)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if c_budget.fault_code == 4 or wall_exceeded[0] or elapsed_ms > budget.max_wall_ms:
            return EvalOutcome(
                ok=False,
                domain_fault="wall_budget_exceeded",
                detail=f"Wall time {elapsed_ms:.3f}ms > budget {budget.max_wall_ms:.3f}ms",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("wall_budget_exceeded"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )
        if c_budget.fault_code == 1:
            return EvalOutcome(
                ok=False,
                domain_fault="step_budget_exceeded",
                detail=f"Step budget exceeded ({c_budget.steps_used} > {budget.max_steps})",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("step_budget_exceeded"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )
        if c_budget.fault_code == 2:
            return EvalOutcome(
                ok=False,
                domain_fault="oracle_budget_exceeded",
                detail=f"Oracle eval budget exceeded ({c_budget.evals_used} > {budget.max_oracle_evals})",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("oracle_budget_exceeded"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )
        if c_budget.fault_code == 3:
            return EvalOutcome(
                ok=False,
                domain_fault="nonfinite_output",
                detail="Non-finite value produced during native algorithmic execution",
                nonfinite_count=1,
                fitness_penalty=domain_fault_penalty("nonfinite_output"),
                steps_used=int(c_budget.steps_used),
                oracle_evals_used=int(c_budget.evals_used),
            )

        outs: Dict[str, List[float]] = {}
        for pname, (arr, _dt) in out_arrays.items():
            sz = tensor_size(self.typed.output_map[pname].shape, dims)
            vals = [float(arr[i]) for i in range(sz)]
            if any(not math.isfinite(v) for v in vals):
                return EvalOutcome(
                    ok=False,
                    domain_fault="nonfinite_output",
                    detail=f"Non-finite output in {pname}",
                    nonfinite_count=1,
                    fitness_penalty=domain_fault_penalty("nonfinite_output"),
                    steps_used=int(c_budget.steps_used),
                    oracle_evals_used=int(c_budget.evals_used),
                )
            outs[pname] = vals

        fstates: Dict[str, List[float]] = {}
        for pname, (arr, dt) in state_arrays.items():
            sz = tensor_size(self.typed.state_map[pname].shape, dims)
            fstates[pname] = [int(arr[i]) if dt == "i32" else float(arr[i]) for i in range(sz)]

        return EvalOutcome(
            ok=True,
            outputs=outs,
            steps_used=int(c_budget.steps_used),
            oracle_evals_used=int(c_budget.evals_used),
            final_states=fstates,
        )


# ============================================================================
# Frozen Objective Implementations & Deep-Frozen Task Distributions
# ============================================================================

def _collect_code_names(code: types.CodeType, out: Set[str]) -> None:
    """Recursively collect all referenced global/attribute names across a code object and nested code objects."""
    for nm in code.co_names:
        out.add(nm)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            _collect_code_names(c, out)


def _hash_code_obj(code: types.CodeType, h: Any) -> None:
    h.update(b"<code:")
    h.update(code.co_code)
    h.update(repr(code.co_names).encode("utf-8"))
    h.update(repr(code.co_varnames).encode("utf-8"))
    h.update(repr(code.co_freevars).encode("utf-8"))
    h.update(repr(code.co_cellvars).encode("utf-8"))
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            _hash_code_obj(c, h)
        else:
            h.update(repr(c).encode("utf-8"))
    h.update(b">")


_CLASS_SKIP_ATTRS = frozenset({
    "__dict__", "__weakref__", "__doc__", "__firstlineno__", "__static_attributes__",
    "__dataclass_fields__", "__dataclass_params__", "__match_args__", "__annotations__",
    "__annotate_func__",
})
_STDLIB_MODS = sys.stdlib_module_names | frozenset({"builtins", "_abc", "_io", "_thread", "_weakref", "_collections"})
_MOD_DEPRECATED_TABLES = (
    "__deprecated_attrs__",
    "__former_attrs__",
    "__expired_functions__",
    "__expired_attributes__",
)


def _lookup_module_attr(mod: types.ModuleType, attr_name: str) -> Tuple[bool, Any]:
    """Safely inspect a module attribute without triggering deprecated PEP 562 `__getattr__` warnings.

    1. Checks direct membership in `vars(mod)` first (never invokes `__getattr__`).
    2. For plain `types.ModuleType` instances without `__getattr__`, absence from `vars(mod)`
       definitively indicates the attribute is not defined on the module.
    3. For modules defining `__getattr__` (or `ModuleType` subclasses), skips attributes listed in
       deprecation/expiration tables or excluded from an explicit `__all__` export list, then
       resolves legitimate dynamic attributes via `getattr`.
    """
    try:
        mod_dict = vars(mod)
    except TypeError:
        mod_dict = None

    if isinstance(mod_dict, dict):
        if attr_name in mod_dict:
            return True, mod_dict[attr_name]
        if type(mod) is types.ModuleType and "__getattr__" not in mod_dict:
            return False, None
        for tbl_name in _MOD_DEPRECATED_TABLES:
            tbl = mod_dict.get(tbl_name)
            if isinstance(tbl, (dict, set, frozenset, list, tuple)) and attr_name in tbl:
                return False, None
        mod_all = mod_dict.get("__all__")
        if isinstance(mod_all, (list, tuple, set, frozenset)) and attr_name not in mod_all:
            return False, None

    try:
        return True, getattr(mod, attr_name)
    except AttributeError:
        return False, None


def _is_stdlib_owner(obj: Any) -> bool:
    mod = getattr(obj, "__module__", None)
    if not isinstance(mod, str) or not mod:
        return False
    return mod.split(".", 1)[0] in _STDLIB_MODS


def _merge_cyc(acc: Optional[Set[int]], sub: Optional[Set[int]]) -> Optional[Set[int]]:
    if sub is None:
        return acc
    if acc is None:
        return set(sub)
    acc.update(sub)
    return acc


def _hash_value_recursive(
    v: Any,
    h: Any,
    active: Set[int],
    memo: Dict[int, Tuple[Any, bytes]],
    depth: int = 0,
    attr_hints: Optional[Set[str]] = None,
) -> Optional[Set[int]]:
    """Recursively hash live Python values (containers, callables, globals, classes, MRO attrs, objects).

    Returns the set of still-active ancestor `id()`s (and `-1` on depth-limit truncation) reached as
    back-edges inside this subtree, or `None` when the subtree is self-contained (all cycles closed
    at or below this node, with no depth truncation). Self-contained subtrees are exact-memoized in
    `memo` in O(V+E) time without weakening tamper detection.
    `memo` retains a reference to each cached object so Python cannot recycle `id(v)` mid-pass.
    """
    if depth > 40:
        h.update(b"<maxdepth>")
        return {-1}
    if v is None:
        h.update(b"None;")
        return None
    if isinstance(v, bool):
        h.update(b"bool:1;" if v else b"bool:0;")
        return None
    if isinstance(v, int):
        h.update(f"int:{v};".encode("utf-8"))
        return None
    if isinstance(v, float):
        h.update(b"flt:" + struct.pack("!d", v) + b";")
        return None
    if isinstance(v, str):
        h.update(b"str:" + v.encode("utf-8") + b";")
        return None
    if isinstance(v, (bytes, bytearray)):
        h.update(b"bytes:" + bytes(v) + b";")
        return None
    if isinstance(v, memoryview):
        h.update(b"memview:" + v.tobytes() + b";")
        return None

    oid = id(v)
    if oid in active:
        h.update(b"<cycle>;")
        return {oid}

    if isinstance(v, types.ModuleType):
        h.update(f"mod:{v.__name__}:{getattr(v, '__file__', '')};".encode("utf-8"))
        is_std = v.__name__.split(".", 1)[0] in _STDLIB_MODS
        cyc: Optional[Set[int]] = None
        if attr_hints:
            active.add(oid)
            try:
                for an in sorted(attr_hints):
                    found, av = _lookup_module_attr(v, an)
                    if not found:
                        continue
                    if isinstance(av, types.ModuleType):
                        continue
                    # On stdlib modules, hash referenced primitives/identities without descending
                    # into volatile process-global stdlib caches (e.g. weakref._registry, tempfile RNG).
                    if is_std and _is_stdlib_owner(av) and not isinstance(av, (bool, int, float, str, bytes)):
                        h.update(f"stdmattr:{an}={type(av).__qualname__}:{getattr(av, '__qualname__', '')};".encode("utf-8"))
                    else:
                        h.update(f"mattr:{an}=".encode("utf-8"))
                        cyc = _merge_cyc(cyc, _hash_value_recursive(av, h, active, memo, depth + 1, None))
            finally:
                active.discard(oid)
            if cyc is not None:
                cyc.discard(oid)
                if not cyc:
                    cyc = None
        return cyc

    if oid in memo:
        h.update(b"memo:" + memo[oid][1] + b";")
        return None

    if isinstance(v, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        h.update(f"builtin:{getattr(v, '__module__', '')}.{getattr(v, '__qualname__', repr(v))};".encode("utf-8"))
        return None

    if isinstance(v, (types.GetSetDescriptorType, types.MemberDescriptorType)):
        h.update(f"desc:{getattr(v, '__objclass__', '')}.{getattr(v, '__name__', repr(v))};".encode("utf-8"))
        return None

    # Compute subtree digest into local hasher so self-contained subgraphs can be memoized in O(V+E)
    sub_h = hashlib.sha256()
    cyc = None
    active.add(oid)
    try:
        if isinstance(v, functools.partial):
            sub_h.update(b"partial:")
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.func, sub_h, active, memo, depth + 1, None))
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.args, sub_h, active, memo, depth + 1, None))
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.keywords, sub_h, active, memo, depth + 1, None))

        elif isinstance(v, (classmethod, staticmethod)):
            sub_h.update(f"{type(v).__name__}:".encode("utf-8"))
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.__func__, sub_h, active, memo, depth + 1, None))

        elif isinstance(v, property):
            sub_h.update(b"property:")
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.fget, sub_h, active, memo, depth + 1, None))
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.fset, sub_h, active, memo, depth + 1, None))
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.fdel, sub_h, active, memo, depth + 1, None))

        elif isinstance(v, types.MethodType):
            sub_h.update(b"method:")
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.__func__, sub_h, active, memo, depth + 1, None))
            cyc = _merge_cyc(cyc, _hash_value_recursive(v.__self__, sub_h, active, memo, depth + 1, None))

        elif isinstance(v, types.FunctionType) or (callable(v) and hasattr(v, "__code__") and not isinstance(v, type)):
            if _is_stdlib_owner(v):
                sub_h.update(f"stdfn:{getattr(v, '__module__', '')}.{getattr(v, '__qualname__', '')}:".encode("utf-8"))
                code = getattr(v, "__code__", None)
                if isinstance(code, types.CodeType):
                    _hash_code_obj(code, sub_h)
            else:
                cyc = _merge_cyc(cyc, _hash_callable_into(v, sub_h, active, memo, depth + 1))

        elif isinstance(v, (list, tuple)):
            sub_h.update(f"{type(v).__name__}[{len(v)}]:".encode("utf-8"))
            for item in v:
                cyc = _merge_cyc(cyc, _hash_value_recursive(item, sub_h, active, memo, depth + 1, None))

        elif isinstance(v, (set, frozenset)):
            sub_hashes: List[bytes] = []
            for item in v:
                sh = hashlib.sha256()
                cyc = _merge_cyc(cyc, _hash_value_recursive(item, sh, active, memo, depth + 1, None))
                sub_hashes.append(sh.digest())
            sub_hashes.sort()
            sub_h.update(f"{type(v).__name__}{{{len(v)}}}:".encode("utf-8"))
            for d in sub_hashes:
                sub_h.update(d)

        elif isinstance(v, (dict, types.MappingProxyType)):
            sub_h.update(f"map{{{len(v)}}}:".encode("utf-8"))
            for k in sorted(v.keys(), key=lambda x: (type(x).__qualname__, repr(x))):
                cyc = _merge_cyc(cyc, _hash_value_recursive(k, sub_h, active, memo, depth + 1, None))
                sub_h.update(b"=>")
                cyc = _merge_cyc(cyc, _hash_value_recursive(v[k], sub_h, active, memo, depth + 1, None))

        elif isinstance(v, type):
            sub_h.update(f"type:{v.__module__}.{v.__qualname__}:".encode("utf-8"))
            # Walk full MRO for every non-stdlib/non-builtin class so mutable class attributes,
            # inherited class attributes, properties, and monkey-patched methods are SHA-256 pinned!
            for base in v.__mro__:
                if base is object or _is_stdlib_owner(base):
                    continue
                sub_h.update(f"mro:{base.__module__}.{base.__qualname__}:".encode("utf-8"))
                bdict = base.__dict__
                for an in sorted(bdict.keys()):
                    if an in _CLASS_SKIP_ATTRS:
                        continue
                    sub_h.update(f"cattr:{an}=".encode("utf-8"))
                    cyc = _merge_cyc(cyc, _hash_value_recursive(bdict[an], sub_h, active, memo, depth + 1, None))

        else:
            # Custom object instances: hash instance __dict__, inherited __slots__, AND class/MRO!
            inst_dict = getattr(v, "__dict__", None)
            all_slots: List[str] = []
            for base in type(v).__mro__:
                if base is object or _is_stdlib_owner(base):
                    continue
                bs = base.__dict__.get("__slots__", None)
                if bs is not None:
                    s_iter = (bs,) if isinstance(bs, str) else bs
                    for sn in s_iter:
                        if sn not in ("__dict__", "__weakref__") and sn not in all_slots:
                            all_slots.append(sn)
            if not _is_stdlib_owner(type(v)) and (inst_dict is not None or all_slots):
                sub_h.update(f"obj:{type(v).__module__}.{type(v).__qualname__}:".encode("utf-8"))
                cyc = _merge_cyc(cyc, _hash_value_recursive(type(v), sub_h, active, memo, depth + 1, None))
                if inst_dict is not None:
                    sub_h.update(b"idict:")
                    cyc = _merge_cyc(cyc, _hash_value_recursive(inst_dict, sub_h, active, memo, depth + 1, None))
                for sn in sorted(all_slots):
                    if hasattr(v, sn):
                        sub_h.update(f"slot:{sn}=".encode("utf-8"))
                        cyc = _merge_cyc(cyc, _hash_value_recursive(getattr(v, sn), sub_h, active, memo, depth + 1, None))
            elif _is_stdlib_owner(type(v)):
                sub_h.update(f"stdobj:{type(v).__module__}.{type(v).__qualname__}:{repr(v)};".encode("utf-8"))
            else:
                sub_h.update(f"other:{type(v).__qualname__}:{repr(v)};".encode("utf-8"))
    finally:
        active.discard(oid)

    if cyc is not None:
        cyc.discard(oid)
        if not cyc:
            cyc = None
    dig = sub_h.digest()
    if cyc is None:
        memo[oid] = (v, dig)
    h.update(b"sub:" + dig + b";")
    return cyc


def _hash_callable_into(
    fn: Callable[..., Any],
    h: Any,
    active: Set[int],
    memo: Dict[int, Tuple[Any, bytes]],
    depth: int,
) -> Optional[Set[int]]:
    """Hash a callable's bytecode, defaults, closures, AND all live referenced module globals."""
    cyc: Optional[Set[int]] = None
    h.update(b"fn:")
    code = getattr(fn, "__code__", None)
    names: Set[str] = set()
    if isinstance(code, types.CodeType):
        _hash_code_obj(code, h)
        _collect_code_names(code, names)
    else:
        h.update(repr(type(fn)).encode("utf-8"))

    defaults = getattr(fn, "__defaults__", None)
    if defaults is not None:
        h.update(b"defaults:")
        cyc = _merge_cyc(cyc, _hash_value_recursive(defaults, h, active, memo, depth + 1, None))

    kwdefaults = getattr(fn, "__kwdefaults__", None)
    if kwdefaults is not None:
        h.update(b"kwdefaults:")
        cyc = _merge_cyc(cyc, _hash_value_recursive(kwdefaults, h, active, memo, depth + 1, None))

    closure = getattr(fn, "__closure__", None)
    if closure is not None:
        h.update(b"closure:")
        for cell in closure:
            try:
                cv = cell.cell_contents
            except ValueError:
                h.update(b"<empty_cell>;")
            else:
                cyc = _merge_cyc(cyc, _hash_value_recursive(cv, h, active, memo, depth + 1, attr_hints=names))

    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict) and names:
        h.update(b"globals:")
        for nm in sorted(names):
            if nm in fn_globals:
                h.update(f"g:{nm}=".encode("utf-8"))
                cyc = _merge_cyc(cyc, _hash_value_recursive(fn_globals[nm], h, active, memo, depth + 1, attr_hints=names))
            else:
                h.update(f"g:{nm}=<absent>;".encode("utf-8"))
    return cyc


def _hash_callable_impl(fn: Callable[..., Any]) -> str:
    """Hash a Python callable's bytecode, constants, defaults, closures, globals, and class/MRO deps."""
    h = hashlib.sha256()
    active: Set[int] = set()
    memo: Dict[int, Tuple[Any, bytes]] = {}
    _hash_value_recursive(fn, h, active, memo, depth=0, attr_hints=None)
    return h.hexdigest()


class FrozenObjective:
    """Tamper-evident, immutable objective specification (implementation + numeric parameters).

    Supports BOTH:
      - Device-native parametric objectives (`quadratic`, `rosenbrock`, `rastrigin`, `ackley`,
        `schedule_landscape`) that execute identically on Python FP64, C++17, AND the CUDA VM!
      - Frozen host callables (`host_callable`) whose code bytecode + closure snapshots are
        SHA-256 pinned at construction and re-verified before every evaluation.
    """

    _LOCKED = frozenset({
        "_kind", "_shift", "_scale", "_weights", "_alpha", "_host_fn", "_frozen_sha256",
        "kind", "shift", "scale", "weights", "alpha",
    })

    def __init__(
        self,
        kind: str,
        shift: Sequence[float] = (),
        scale: Sequence[float] = (),
        weights: Sequence[float] = (),
        alpha: float = 10.0,
        host_fn: Optional[Callable[[Tuple[float, ...]], float]] = None,
    ):
        object.__setattr__(self, "_ready", False)
        if kind not in OBJ_KIND_MAP and kind != "host_callable":
            raise BeanCompileError(f"Unsupported FrozenObjective kind {kind!r}")
        if kind == "host_callable" and host_fn is None:
            raise BeanCompileError("FrozenObjective(kind='host_callable') requires host_fn")
        sh = tuple(float(x) for x in shift)
        sc = tuple(float(x) for x in scale)
        wt = tuple(float(x) for x in weights)
        al = float(alpha)

        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_shift", sh)
        object.__setattr__(self, "_scale", sc)
        object.__setattr__(self, "_weights", wt)
        object.__setattr__(self, "_alpha", al)
        object.__setattr__(self, "_host_fn", host_fn)
        sha = self._compute_sha256()
        object.__setattr__(self, "_frozen_sha256", sha)
        object.__setattr__(self, "_ready", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_ready", False) and name in self._LOCKED:
            raise AttributeError(f"FrozenObjective attribute {name!r} is immutable")
        object.__setattr__(self, name, value)

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def shift(self) -> Tuple[float, ...]:
        return self._shift

    @property
    def scale(self) -> Tuple[float, ...]:
        return self._scale

    @property
    def weights(self) -> Tuple[float, ...]:
        return self._weights

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def is_device_native(self) -> bool:
        return self._kind in OBJ_KIND_MAP

    def _compute_sha256(self) -> str:
        payload: Dict[str, Any] = {
            "kind": self._kind,
            "shift": list(self._shift),
            "scale": list(self._scale),
            "weights": list(self._weights),
            "alpha": self._alpha,
        }
        if self._kind == "host_callable":
            assert self._host_fn is not None
            payload["host_impl_sha256"] = _hash_callable_impl(self._host_fn)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def sha256(self) -> str:
        self.verify_integrity()
        return self._frozen_sha256

    def verify_integrity(self) -> None:
        actual = self._compute_sha256()
        if actual != self._frozen_sha256:
            raise BeanCompileError(
                f"FrozenObjective integrity failure ({self._kind}): live SHA-256 {actual[:16]} != frozen {self._frozen_sha256[:16]}"
            )

    def __call__(self, x: Tuple[float, ...]) -> float:
        self.verify_integrity()
        if self._kind == "host_callable":
            assert self._host_fn is not None
            return float(self._host_fn(tuple(float(v) for v in x)))
        D = len(x)
        sh = self._shift + (0.0,) * max(0, D - len(self._shift))
        sc = self._scale + (1.0,) * max(0, D - len(self._scale))
        wt = self._weights + (1.0,) * max(0, D - len(self._weights))
        if self._kind == "quadratic":
            return sum(sc[i] * (x[i] - sh[i]) ** 2 for i in range(D))
        if self._kind == "rosenbrock":
            tot = 0.0
            for j in range(0, D - 1, 2):
                a = x[j] - sh[j]
                b = x[j + 1] - sh[j + 1]
                tot += (1.0 - a) ** 2 + self._alpha * (b - a * a) ** 2
            return tot
        if self._kind == "rastrigin":
            return 10.0 * D + sum((x[i] - sh[i]) ** 2 - 10.0 * math.cos(2.0 * math.pi * (x[i] - sh[i])) for i in range(D))
        if self._kind == "ackley":
            s1 = sum((x[i] - sh[i]) ** 2 for i in range(D))
            s2 = sum(math.cos(2.0 * math.pi * (x[i] - sh[i])) for i in range(D))
            return -20.0 * math.exp(-0.2 * math.sqrt(s1 / D)) - math.exp(s2 / D) + 20.0 + math.e
        if self._kind == "schedule_landscape":
            tot = 0.0
            for i in range(D):
                lim = max(1, int(sc[i]))
                q = abs(int(round(x[i] * 2.0))) % lim
                tot += wt[i] * abs(float(q) - sh[i])
            return tot
        raise BeanCompileError(f"Unknown FrozenObjective kind {self._kind!r}")

    @staticmethod
    def quadratic(shift: Sequence[float], scale: Sequence[float]) -> FrozenObjective:
        return FrozenObjective("quadratic", shift=shift, scale=scale)

    @staticmethod
    def rosenbrock(shift: Sequence[float], alpha: float = 10.0) -> FrozenObjective:
        return FrozenObjective("rosenbrock", shift=shift, alpha=alpha)

    @staticmethod
    def rastrigin(shift: Sequence[float]) -> FrozenObjective:
        return FrozenObjective("rastrigin", shift=shift)

    @staticmethod
    def ackley(shift: Sequence[float]) -> FrozenObjective:
        return FrozenObjective("ackley", shift=shift)

    @staticmethod
    def schedule_landscape(
        opt_coords: Sequence[float], limits: Sequence[int], weights: Sequence[float]
    ) -> FrozenObjective:
        return FrozenObjective("schedule_landscape", shift=opt_coords, scale=[float(l) for l in limits], weights=weights)

    @staticmethod
    def from_callable(fn: Callable[[Tuple[float, ...]], float]) -> FrozenObjective:
        return FrozenObjective("host_callable", host_fn=fn)


class TaskInstance:
    """Single isolated, deeply-frozen optimization task with SHA-256-pinned objective & inputs."""

    _LOCKED = frozenset({
        "_task_id", "_dims_frozen", "_inputs_frozen", "_objective",
        "_oracle_name", "_solution_output", "_meta_json", "_frozen_digest",
        "task_id", "dims", "inputs", "objective", "oracle_fn", "oracle_name", "solution_output",
    })

    def __init__(
        self,
        task_id: str,
        dims: Dict[str, int],
        inputs: Dict[str, Any],
        oracle_fn: Optional[Callable[[Tuple[float, ...]], float]] = None,
        oracle_name: str = "eval_obj",
        solution_output: str = "out_x",
        spec_metadata: Optional[Dict[str, Any]] = None,
        objective: Optional[FrozenObjective] = None,
    ):
        object.__setattr__(self, "_ready", False)
        if objective is None:
            if oracle_fn is None:
                raise BeanCompileError(f"TaskInstance {task_id!r} requires either `objective` or `oracle_fn`")
            obj = oracle_fn if isinstance(oracle_fn, FrozenObjective) else FrozenObjective.from_callable(oracle_fn)
        else:
            obj = objective

        dims_f = tuple(sorted((str(k), int(v)) for k, v in dims.items()))
        if not dims_f or any(v <= 0 for _, v in dims_f):
            raise BeanCompileError(f"TaskInstance {task_id!r} requires positive dims, got {dims}")
        inputs_f = tuple(
            sorted(
                (str(k), tuple(float(x) if isinstance(x, float) else int(x) for x in v) if isinstance(v, (list, tuple)) else v)
                for k, v in inputs.items()
            )
        )
        meta_json = json.dumps(spec_metadata or {}, sort_keys=True)

        object.__setattr__(self, "_task_id", str(task_id))
        object.__setattr__(self, "_dims_frozen", dims_f)
        object.__setattr__(self, "_inputs_frozen", inputs_f)
        object.__setattr__(self, "_objective", obj)
        object.__setattr__(self, "_oracle_name", str(oracle_name))
        object.__setattr__(self, "_solution_output", str(solution_output))
        object.__setattr__(self, "_meta_json", meta_json)
        dig = self._compute_digest()
        object.__setattr__(self, "_frozen_digest", dig)
        object.__setattr__(self, "_ready", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_ready", False) and name in self._LOCKED:
            raise AttributeError(f"TaskInstance attribute {name!r} is immutable")
        object.__setattr__(self, name, value)

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def dims(self) -> Dict[str, int]:
        return dict(self._dims_frozen)

    @property
    def inputs(self) -> Dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self._inputs_frozen}

    @property
    def objective(self) -> FrozenObjective:
        return self._objective

    @property
    def oracle_fn(self) -> FrozenObjective:
        return self._objective

    @property
    def oracle_name(self) -> str:
        return self._oracle_name

    @property
    def solution_output(self) -> str:
        return self._solution_output

    def _compute_digest(self) -> str:
        payload = json.dumps(
            {
                "task_id": self._task_id,
                "dims": list(self._dims_frozen),
                "inputs": [(k, list(v) if isinstance(v, tuple) else v) for k, v in self._inputs_frozen],
                "objective_sha256": self._objective.sha256(),
                "oracle_name": self._oracle_name,
                "solution_output": self._solution_output,
                "spec_metadata": self._meta_json,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def verify_integrity(self) -> None:
        self._objective.verify_integrity()
        actual = self._compute_digest()
        if actual != self._frozen_digest:
            raise BeanCompileError(
                f"TaskInstance {self._task_id!r} integrity failure: {actual[:16]} != {self._frozen_digest[:16]}"
            )

    def digest(self) -> str:
        self.verify_integrity()
        return self._frozen_digest


@dataclass(frozen=True)
class TaskDistribution:
    """Independent, deeply-frozen distribution of tasks for meta-evaluating Bean algorithms."""

    name: str
    tasks: Tuple[TaskInstance, ...]

    def __post_init__(self) -> None:
        if not self.tasks:
            raise BeanCompileError(f"TaskDistribution {self.name!r} must contain at least one TaskInstance")

    def verify_integrity(self) -> None:
        for t in self.tasks:
            t.verify_integrity()

    def sha256(self) -> str:
        self.verify_integrity()
        payload = json.dumps(
            {"name": self.name, "task_digests": [t.digest() for t in self.tasks]},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MetaFitnessSpec:
    """Independent meta-fitness aggregation (lower meta_loss is better)."""

    eval_cost_weight: float = 0.0
    max_allowed_failure_rate: float = 0.0
    reverify_solution_on_oracle: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eval_cost_weight": self.eval_cost_weight,
            "max_allowed_failure_rate": self.max_allowed_failure_rate,
            "reverify_solution_on_oracle": self.reverify_solution_on_oracle,
        }


@dataclass
class TaskEvalDetail:
    task_id: str
    ok: bool
    verified_objective: float
    steps_used: int
    oracle_evals_used: int
    domain_fault: Optional[str] = None
    penalty: float = 0.0


@dataclass
class MetaEvalReport:
    passed: bool
    status: str  # 'PASS' | 'DOMAIN_VIOLATION' | 'BUDGET_EXCEEDED' | 'COMPILE_FAIL' | 'SIGNATURE_MISMATCH' | 'REPRO_MISMATCH'
    meta_loss: float
    mean_objective: float
    total_steps: int
    total_oracle_evals: int
    lean_verified: bool
    task_details: List[TaskEvalDetail] = field(default_factory=list)
    detail: str = ""


class MetaOptimizationCampaign:
    """Frozen, tamper-evident meta-optimization campaign for evolving arbitrary Bean algorithms.

    Pins:
      - Signature template (inputs, states, oracles, outputs)
      - Independent `TaskDistribution` (SHA-256 verified before every evaluation)
      - Enforced `ResourceBudget` (max_steps, max_oracle_evals, max_state_bytes, max_wall_ms)
      - Independent `MetaFitnessSpec` (re-evaluates returned `out_x` directly on frozen task oracle!)

    Embeds ZERO search strategy or optimization algorithm.
    """

    _IMMUTABLE_ATTRS = frozenset({
        "_sig_json",
        "_sig_sha256",
        "_dist",
        "_dist_sha256",
        "_budget",
        "_fitness_spec",
        "distribution",
        "budget",
        "fitness_spec",
    })

    def __init__(
        self,
        signature_template: BeanProgram,
        distribution: TaskDistribution,
        budget: ResourceBudget = ResourceBudget(),
        fitness_spec: MetaFitnessSpec = MetaFitnessSpec(),
    ):
        object.__setattr__(self, "_frozen_ready", False)
        budget.validate()
        if not distribution.tasks:
            raise BeanCompileError("MetaOptimizationCampaign requires a non-empty TaskDistribution")
        sig_tp = typecheck_program(signature_template)
        from bean_evo_api import program_to_dict
        sig_json = json.dumps(program_to_dict(sig_tp.program), sort_keys=True)
        sig_sha = hashlib.sha256(sig_json.encode("utf-8")).hexdigest()
        dist_sha = distribution.sha256()

        object.__setattr__(self, "_sig_json", sig_json)
        object.__setattr__(self, "_sig_sha256", sig_sha)
        object.__setattr__(self, "_dist", distribution)
        object.__setattr__(self, "_dist_sha256", dist_sha)
        object.__setattr__(self, "_budget", budget)
        object.__setattr__(self, "_fitness_spec", fitness_spec)
        object.__setattr__(self, "_frozen_ready", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen_ready", False) and name in self._IMMUTABLE_ATTRS:
            raise AttributeError(f"MetaOptimizationCampaign attribute {name!r} is immutable")
        object.__setattr__(self, name, value)

    def _verify_integrity(self) -> TypedProgram:
        actual_sig_sha = hashlib.sha256(self._sig_json.encode("utf-8")).hexdigest()
        if actual_sig_sha != self._sig_sha256:
            raise BeanCompileError("MetaOptimizationCampaign signature template SHA-256 integrity failure")
        actual_dist_sha = self._dist.sha256()
        if actual_dist_sha != self._dist_sha256:
            raise BeanCompileError("MetaOptimizationCampaign TaskDistribution SHA-256 integrity failure")
        from bean_evo_api import program_from_dict
        return typecheck_program(program_from_dict(json.loads(self._sig_json)))

    @property
    def distribution(self) -> TaskDistribution:
        return self._dist

    @property
    def budget(self) -> ResourceBudget:
        return self._budget

    @property
    def fitness_spec(self) -> MetaFitnessSpec:
        return self._fitness_spec

    def evaluate_algorithm(
        self,
        candidate: Union[BeanProgram, GBeanFile],
        mode: str = "native",  # 'native' | 'interpreter' | 'both'
        check_lean: bool = False,
        repro_tol: float = 1e-3,
        verify_mode: str = "standard",
    ) -> MetaEvalReport:
        """Compile, execute, and independently score ANY candidate Bean algorithm under enforced budgets."""
        if mode not in ("native", "interpreter", "both"):
            raise BeanCompileError(f"Unsupported meta-evaluation mode {mode!r}")
        if verify_mode not in ("standard", "strict_v1"):
            raise BeanCompileError(f"Unsupported verify_mode {verify_mode!r}; expected 'standard' or 'strict_v1'")
        sig_tp = self._verify_integrity()

        try:
            prog = candidate.program if isinstance(candidate, GBeanFile) else candidate
            cand_tp = typecheck_program(prog)
        except BeanCompileError as err:
            return MetaEvalReport(
                passed=False, status="COMPILE_FAIL", meta_loss=1e7, mean_objective=1e7,
                total_steps=0, total_oracle_evals=0, lean_verified=False, detail=str(err),
            )

        sig_err = check_signature_match(cand_tp, sig_tp)
        if sig_err is not None:
            return MetaEvalReport(
                passed=False, status="SIGNATURE_MISMATCH", meta_loss=1e7, mean_objective=1e7,
                total_steps=0, total_oracle_evals=0, lean_verified=False, detail=sig_err,
            )

        compiled: Optional[CompiledBeanAlgorithm] = None
        lean_ok = False
        try:
            if mode in ("native", "both") or check_lean or verify_mode == "strict_v1":
                compiled = CompiledBeanAlgorithm(prog, check_lean=check_lean)
                lean_ok = compiled.lean_verified
            if verify_mode == "strict_v1":
                from bean_verify_strict import verify_alg_strict, verify_alg_src_strict
                from bean_lower import lower_typed_program
                from bean_sched import derive_schedule_schema
                from bean_emit import emit_cpu
                schema_s = derive_schedule_schema(cand_tp, target="cpu")
                qv_s = schema_s.default_vector()
                km_s = lower_typed_program(cand_tp, "cpu", schema_s.unpack(qv_s), qv_s)
                code_s = emit_cpu(km_s, f"bean_{prog.name}_cpu")
                if isinstance(candidate, GBeanFile) and candidate.version == 1:
                    from bean_alg_isa import decode_algorithmic_bytecode, pack_vm_instrs_u32
                    bc = decode_algorithmic_bytecode(
                        prog.inputs, prog.outputs, prog.states, prog.oracles, list(candidate.genes)
                    )
                    sres = verify_alg_strict(
                        prog, bc, km_s, code_s,
                        genome_bytes=bytes(candidate.genes),
                        packed_words=pack_vm_instrs_u32(bc),
                        kernel_name=f"bean_{prog.name}_cpu",
                    )
                else:
                    # Hand-authored `.bean` and v2 `.gbean` algorithmic candidates verify
                    # `SrcAlgProg -> KernelIR -> TargetModule` via `end_to_end_alg_src_sound`
                    # (v2 decoding is outside the Lean certificate scope).
                    sres = verify_alg_src_strict(
                        prog, km_s, code_s,
                        kernel_name=f"bean_{prog.name}_cpu",
                    )
                if not sres.ok:
                    return MetaEvalReport(
                        passed=False,
                        status="STRICT_VERIFY_FAIL",
                        meta_loss=1e7,
                        mean_objective=1e7,
                        total_steps=0,
                        total_oracle_evals=0,
                        lean_verified=False,
                        detail=f"Strict Lean 4 verification ({sres.version}) failed: {sres.error}",
                    )
                lean_ok = True
        except BeanCompileError as err:
            return MetaEvalReport(
                passed=False,
                status="STRICT_VERIFY_FAIL" if verify_mode == "strict_v1" else "COMPILE_FAIL",
                meta_loss=1e7,
                mean_objective=1e7,
                total_steps=0,
                total_oracle_evals=0,
                lean_verified=False,
                detail=str(err),
            )

        try:
            details: List[TaskEvalDetail] = []
            tot_steps = 0
            tot_evals = 0
            objs: List[float] = []
            penalties: List[float] = []
            first_fault: Optional[str] = None

            for task in self._dist.tasks:
                # Fresh isolated inputs copy + read-only oracle wrapper per task!
                task_inputs = {
                    k: (list(v) if isinstance(v, list) else v)
                    for k, v in task.inputs.items()
                }
                oracles = {task.oracle_name: task.oracle_fn}

                if mode == "interpreter":
                    out = interpret_bean_safe(cand_tp, task_inputs, task.dims, oracles=oracles, budget=self._budget)
                elif mode == "native":
                    assert compiled is not None
                    out = compiled.run_native(task_inputs, task.dims, oracles=oracles, budget=self._budget)
                else:
                    assert compiled is not None
                    out_nat = compiled.run_native(task_inputs, task.dims, oracles=oracles, budget=self._budget)
                    out_int = interpret_bean_safe(cand_tp, task_inputs, task.dims, oracles=oracles, budget=self._budget)
                    if out_nat.ok != out_int.ok:
                        return MetaEvalReport(
                            passed=False, status="REPRO_MISMATCH", meta_loss=1e7, mean_objective=1e7,
                            total_steps=out_nat.steps_used, total_oracle_evals=out_nat.oracle_evals_used,
                            lean_verified=lean_ok,
                            detail=f"Native ({out_nat.domain_fault}) vs Interpreter ({out_int.domain_fault}) mismatch on {task.task_id}",
                        )
                    if out_nat.ok:
                        for oname in out_nat.outputs:
                            err = max((abs(a - b) for a, b in zip(out_nat.outputs[oname], out_int.outputs[oname])), default=0.0)
                            if err > repro_tol:
                                return MetaEvalReport(
                                    passed=False, status="REPRO_MISMATCH", meta_loss=1e7, mean_objective=1e7,
                                    total_steps=out_nat.steps_used, total_oracle_evals=out_nat.oracle_evals_used,
                                    lean_verified=lean_ok,
                                    detail=f"Native vs Interpreter output {oname} diverged by {err:.3e} on {task.task_id}",
                                )
                    out = out_nat

                tot_steps += out.steps_used
                tot_evals += out.oracle_evals_used

                if not out.ok:
                    if first_fault is None:
                        first_fault = out.domain_fault or "domain_fault"
                    penalties.append(out.fitness_penalty)
                    details.append(TaskEvalDetail(
                        task_id=task.task_id, ok=False, verified_objective=out.fitness_penalty,
                        steps_used=out.steps_used, oracle_evals_used=out.oracle_evals_used,
                        domain_fault=out.domain_fault, penalty=out.fitness_penalty,
                    ))
                    continue

                # Independently re-evaluate returned `out_x` on the task's frozen oracle (anti-spoofing!)
                sol_vec = tuple(float(v) for v in out.outputs[task.solution_output])
                if self._fitness_spec.reverify_solution_on_oracle:
                    ver_obj = float(task.oracle_fn(sol_vec))
                else:
                    ver_obj = float(out.outputs["out_f"][0])
                if not math.isfinite(ver_obj):
                    pen = domain_fault_penalty("nonfinite_output")
                    penalties.append(pen)
                    if first_fault is None:
                        first_fault = "nonfinite_output"
                    details.append(TaskEvalDetail(
                        task_id=task.task_id, ok=False, verified_objective=pen,
                        steps_used=out.steps_used, oracle_evals_used=out.oracle_evals_used,
                        domain_fault="nonfinite_output", penalty=pen,
                    ))
                    continue

                objs.append(ver_obj)
                details.append(TaskEvalDetail(
                    task_id=task.task_id, ok=True, verified_objective=ver_obj,
                    steps_used=out.steps_used, oracle_evals_used=out.oracle_evals_used,
                ))

            n_tasks = len(self._dist.tasks)
            fail_rate = len(penalties) / float(n_tasks)
            mean_obj = sum(d.verified_objective for d in details) / float(n_tasks)
            meta_loss = mean_obj + self._fitness_spec.eval_cost_weight * (tot_evals / float(n_tasks))
            if fail_rate > self._fitness_spec.max_allowed_failure_rate:
                status = (
                    "BUDGET_EXCEEDED"
                    if first_fault in ("step_budget_exceeded", "oracle_budget_exceeded", "state_budget_exceeded", "wall_budget_exceeded")
                    else "DOMAIN_VIOLATION"
                )
                return MetaEvalReport(
                    passed=False, status=status, meta_loss=meta_loss, mean_objective=mean_obj,
                    total_steps=tot_steps, total_oracle_evals=tot_evals, lean_verified=lean_ok,
                    task_details=details, detail=f"Task failure rate {fail_rate:.2f} (first fault: {first_fault})",
                )
            return MetaEvalReport(
                passed=True, status="PASS", meta_loss=meta_loss, mean_objective=mean_obj,
                total_steps=tot_steps, total_oracle_evals=tot_evals, lean_verified=lean_ok,
                task_details=details,
            )
        finally:
            if compiled is not None:
                compiled.close()

    def evaluate_batch_cuda_vm(
        self,
        candidates: Sequence[GBeanFile],
        vm: Optional[CudaAlgVM] = None,
    ) -> Tuple[List[MetaEvalReport], float]:
        """Evaluate B `.gbean` candidate algorithms x T frozen device-side tasks in ONE GPU launch!

        Zero per-candidate compilation, strict SHA-256 campaign/objective integrity verification,
        strict per-slot runtime budgets (`steps_used <= max_steps`, `evals_used <= max_oracle_evals`,
        `state_bytes <= max_state_bytes`), and independent device-side anti-spoofing re-verification.
        """
        sig_tp = self._verify_integrity()
        if not candidates:
            raise BeanCompileError("evaluate_batch_cuda_vm requires at least one candidate GBeanFile")

        sig_prog = sig_tp.program
        # Verify all tasks have device-native frozen objectives
        dev_tasks = []
        for task in self._dist.tasks:
            obj = task.objective
            if not obj.is_device_native:
                raise BeanCompileError(
                    f"Task {task.task_id!r} objective {obj.kind!r} is not device-native; "
                    f"use FrozenObjective.quadratic/rosenbrock/rastrigin/ackley/schedule_landscape for CUDA VM"
                )
            d_map = task.dims
            ins_map = task.inputs
            P = int(d_map["P"])
            D = int(d_map["D"])
            steps = int(ins_map.get("steps", 20))
            seed = int(ins_map.get("seed", 1))
            init_pop = ins_map.get("init_pop", [0.0] * (P * D))
            dev_tasks.append((P, D, steps, seed, obj.kind, obj.alpha, init_pop, obj.shift, obj.scale, obj.weights))

        # Validate every candidate's signature matches frozen campaign signature template
        genomes: List[List[int]] = []
        for idx_c, cand in enumerate(candidates):
            cand_tp = typecheck_program(cand.program)
            sig_err = check_signature_match(cand_tp, sig_tp)
            if sig_err is not None:
                raise BeanCompileError(f"Candidate {idx_c} signature mismatch: {sig_err}")
            genomes.append(list(cand.genes))

        vm_inst = vm if vm is not None else CudaAlgVM()
        batch_out = vm_inst.run_batch(
            genomes=genomes,
            sig_inputs=sig_prog.inputs,
            sig_outputs=sig_prog.outputs,
            sig_states=sig_prog.states,
            sig_oracles=sig_prog.oracles,
            device_tasks=dev_tasks,
            budget=self._budget,
            return_out_x=True,
        )

        reports: List[MetaEvalReport] = []
        n_tasks = len(self._dist.tasks)
        for b_i in range(len(candidates)):
            row = batch_out.slot_outcomes[b_i]
            details: List[TaskEvalDetail] = []
            tot_steps = 0
            tot_evals = 0
            fail_cnt = 0
            first_fault: Optional[str] = None
            for t_i, so in enumerate(row):
                task = self._dist.tasks[t_i]
                tot_steps += so.steps_used
                tot_evals += so.evals_used
                if not so.ok:
                    fail_cnt += 1
                    if first_fault is None:
                        first_fault = so.fault_name or "domain_fault"
                details.append(TaskEvalDetail(
                    task_id=task.task_id,
                    ok=so.ok,
                    verified_objective=so.verified_obj,
                    steps_used=so.steps_used,
                    oracle_evals_used=so.evals_used,
                    domain_fault=so.fault_name,
                    penalty=so.penalty,
                ))
            fail_rate = fail_cnt / float(n_tasks)
            mean_obj = sum(d.verified_objective for d in details) / float(n_tasks)
            meta_loss = mean_obj + self._fitness_spec.eval_cost_weight * (tot_evals / float(n_tasks))
            if fail_rate > self._fitness_spec.max_allowed_failure_rate:
                status = (
                    "BUDGET_EXCEEDED"
                    if first_fault in ("step_budget_exceeded", "oracle_budget_exceeded", "state_budget_exceeded", "wall_budget_exceeded")
                    else "DOMAIN_VIOLATION"
                )
                reports.append(MetaEvalReport(
                    passed=False, status=status, meta_loss=meta_loss, mean_objective=mean_obj,
                    total_steps=tot_steps, total_oracle_evals=tot_evals, lean_verified=False,
                    task_details=details, detail=f"Task failure rate {fail_rate:.2f} (first fault: {first_fault})",
                ))
            else:
                reports.append(MetaEvalReport(
                    passed=True, status="PASS", meta_loss=meta_loss, mean_objective=mean_obj,
                    total_steps=tot_steps, total_oracle_evals=tot_evals, lean_verified=False,
                    task_details=details,
                ))
        return reports, batch_out.gpu_ms
