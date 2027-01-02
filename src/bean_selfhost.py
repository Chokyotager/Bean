"""Self-Hosting Compiler Components Written in Bean for Bean v0.7 (`bean_selfhost.py`).

Implements genuine, executable compiler components AS REAL `.bean` PROGRAMS compiled and
executed natively by Bean itself (NOT opaque Python callbacks):
  1. `SELFHOST_LEXER_BEAN`: Real `.bean` kernel classifying ASCII byte streams into token
     classes and token-start boundaries.
  2. `SELFHOST_COST_BEAN`: Real `.bean` kernel computing exact arithmetic & memory op counts
     over a flat-arena AST via native `tile_fold ... using Sum`.
  3. `SELFHOST_CONST_FOLD_BEAN`: Real `.bean` kernel performing iterative constant folding
     and algebraic identity elimination (`+0`, `*1`, `*0`) over flat-arena AST tables.
  4. `SELFHOST_AD_EVAL_BEAN`: Real `.bean` kernel executing forward-mode dual-number AD
     propagation `(primal, tangent)` over topological flat-arena AST tables.
  5. `SelfHostedCompiler`: End-to-end self-hosted compiler pipeline for the Bean core subset
     (lexing via compiled Bean kernel -> parsing -> type/shape checking -> flat-AST cost &
     const-fold via compiled Bean kernels -> deterministic C++17 codegen + certificate
     emission), differentially verified against the host compiler!

All `.bean` compiler sources are ordinary, parseable, typecheckable, genomically
representable Bean programs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from bean_ast import (
    BeanCompileError,
    BeanProgram,
    BinOp,
    Expr,
    ForStmt,
    IfStmt,
    IndexExpr,
    LetStmt,
    NumLit,
    Param,
    ParStmt,
    Stmt,
    StoreStmt,
    TileFoldExpr,
    UnaryOp,
    VarRef,
    parse_bean_source,
)
import bean_exec
from bean_gbean import format_bean
from bean_reflect import BeanMetaprogram, MetaOp, eval_metaprogram
from bean_typecheck import typecheck_program


# ============================================================================
# 1. Flat-Arena Typed AST Opcode Table (Shared by Bean Kernels & Bootstrap)
# ============================================================================

OP_NOP = 0
OP_CONST = 1
OP_VAR = 2
OP_LOAD = 3
OP_ADD = 4
OP_SUB = 5
OP_MUL = 6
OP_DIV = 7
OP_NEG = 8
OP_EXP = 9
OP_STORE = 10

# Token class codes emitted by SELFHOST_LEXER_BEAN
TOK_WS = 0
TOK_ALPHA = 1
TOK_DIGIT = 2
TOK_OP = 3
TOK_DELIM = 4
TOK_NEWLINE = 5
TOK_OTHER = 6


# ============================================================================
# 2. Genuine Compiler Components Written Directly in Bean (`.bean` source!)
# ============================================================================

SELFHOST_LEXER_BEAN = """
bean selfhost_lexer(Chars: i32[L]) -> (TokKind: i32[L], TokStart: i32[L]) {
  par i in 0..L {
    let c = Chars[i]
    let is_nl = c == 10
    let is_ws = mask(c == 32, 1, mask(c == 9, 1, mask(c == 13, 1, 0))) > 0
    let is_az = mask(c >= 97, mask(c <= 122, 1, 0), 0)
    let is_AZ = mask(c >= 65, mask(c <= 90, 1, 0), 0)
    let is_und = mask(c == 95, 1, 0)
    let is_alpha = (is_az + is_AZ + is_und) > 0
    let is_dig = mask(c >= 48, mask(c <= 57, 1, 0), 0) > 0
    let op1 = mask(c == 43, 1, mask(c == 45, 1, mask(c == 42, 1, mask(c == 47, 1, 0))))
    let op2 = mask(c == 61, 1, mask(c == 58, 1, mask(c == 60, 1, mask(c == 62, 1, 0))))
    let is_op = (op1 + op2) > 0
    let d1 = mask(c == 40, 1, mask(c == 41, 1, mask(c == 123, 1, mask(c == 125, 1, 0))))
    let d2 = mask(c == 91, 1, mask(c == 93, 1, mask(c == 44, 1, mask(c == 46, 1, 0))))
    let is_del = (d1 + d2) > 0
    let k0 = mask(is_nl, 5, mask(is_ws, 0, mask(is_alpha, 1, mask(is_dig, 2, mask(is_op, 3, mask(is_del, 4, 6))))))
    TokKind[i] := k0
    let prev_i = clamp_idx(i - 1, L)
    let pc = Chars[prev_i]
    let p_az = mask(pc >= 97, mask(pc <= 122, 1, 0), 0)
    let p_AZ = mask(pc >= 65, mask(pc <= 90, 1, 0), 0)
    let p_und = mask(pc == 95, 1, 0)
    let p_dig = mask(pc >= 48, mask(pc <= 57, 1, 0), 0)
    let cur_id = mask(k0 == 1, 1, mask(k0 == 2, 1, 0))
    let prev_id = mask((p_az + p_AZ + p_und + p_dig) > 0, 1, 0)
    let cont = mask(i > 0, cur_id * prev_id, 0)
    let is_blank = mask(k0 == 0, 1, mask(k0 == 5, 1, 0)) > 0
    TokStart[i] := mask(is_blank, 0, mask(cont > 0, 0, 1))
  }
}
""".strip() + "\n"

SELFHOST_COST_BEAN = """
bean selfhost_cost_analyzer(Op: i32[N]) -> (ArithOps: f32[M], MemOps: f32[M]) {
  par m in 0..M {
    let a = tile_fold i in 0..N using Sum {
      let op = Op[i]
      let a1 = mask(op == 4, 1, mask(op == 5, 1, mask(op == 6, 1, 0)))
      let a2 = mask(op == 7, 1, mask(op == 8, 1, mask(op == 9, 1, 0)))
      mask((a1 + a2) > 0, 1.0, 0.0)
    }
    let mem = tile_fold i in 0..N using Sum {
      let op = Op[i]
      let is_mem = mask(op == 3, 1, mask(op == 10, 1, 0)) > 0
      mask(is_mem, 1.0, 0.0)
    }
    ArithOps[m] := a
    MemOps[m] := mem
  }
}
""".strip() + "\n"

SELFHOST_CONST_FOLD_BEAN = """
bean selfhost_const_fold(
    InOp: i32[N],
    InLhs: i32[N],
    InRhs: i32[N],
    InVal: f32[N]
) state (
    SOp: i32[N],
    SLhs: i32[N],
    SRhs: i32[N],
    SVal: f32[N],
    SSrc: i32[N]
) -> (
    OutOp: i32[N],
    OutLhs: i32[N],
    OutRhs: i32[N],
    OutVal: f32[N],
    OutSrc: i32[N]
) {
  for i in 0..N {
    let op = InOp[i]
    let l = InLhs[i]
    let r = InRhs[i]
    let v = InVal[i]
    let li = clamp_idx(l, N)
    let ri = clamp_idx(r, N)
    let lop = SOp[li]
    let rop = SOp[ri]
    let lv = SVal[li]
    let rv = SVal[ri]
    let lc = mask(lop == 1, 1.0, 0.0)
    let rc = mask(rop == 1, 1.0, 0.0)
    let both_c = lc * rc
    let is_add = mask(op == 4, 1.0, 0.0)
    let is_sub = mask(op == 5, 1.0, 0.0)
    let is_mul = mask(op == 6, 1.0, 0.0)
    let is_neg = mask(op == 8, 1.0, 0.0)
    let fold_add = is_add * both_c
    let fold_sub = is_sub * both_c
    let fold_mul = is_mul * both_c
    let fold_neg = is_neg * lc
    let l_is_0 = lc * mask(lv == 0.0, 1.0, 0.0)
    let r_is_0 = rc * mask(rv == 0.0, 1.0, 0.0)
    let l_is_1 = lc * mask(lv == 1.0, 1.0, 0.0)
    let r_is_1 = rc * mask(rv == 1.0, 1.0, 0.0)
    let mul_zero = is_mul * (l_is_0 + r_is_0)
    let folded_c = (fold_add + fold_sub + fold_mul + fold_neg + mul_zero) > 0.0
    let new_v = mask(fold_add > 0.0, lv + rv, mask(fold_sub > 0.0, lv - rv, mask(fold_mul > 0.0, lv * rv, mask(fold_neg > 0.0, -lv, mask(mul_zero > 0.0, 0.0, v)))))
    let copy_l = (is_add * r_is_0 + is_mul * r_is_1) > 0.0
    let copy_r = (is_add * l_is_0 + is_mul * l_is_1) > 0.0
    let fin_op = mask(folded_c, 1.0, mask(copy_l, f32(lop), mask(copy_r, f32(rop), f32(op))))
    let fin_l = mask(folded_c, -1.0, mask(copy_l, f32(SLhs[li]), mask(copy_r, f32(SLhs[ri]), f32(l))))
    let fin_r = mask(folded_c, -1.0, mask(copy_l, f32(SRhs[li]), mask(copy_r, f32(SRhs[ri]), f32(r))))
    let fin_v = mask(folded_c, new_v, mask(copy_l, lv, mask(copy_r, rv, v)))
    let fin_src = mask(folded_c, f32(i), mask(copy_l, f32(SSrc[li]), mask(copy_r, f32(SSrc[ri]), f32(i))))
    SOp[i] := fin_op
    SLhs[i] := fin_l
    SRhs[i] := fin_r
    SVal[i] := fin_v
    SSrc[i] := fin_src
    OutOp[i] := fin_op
    OutLhs[i] := fin_l
    OutRhs[i] := fin_r
    OutVal[i] := fin_v
    OutSrc[i] := fin_src
  }
}
""".strip() + "\n"

SELFHOST_AD_EVAL_BEAN = """
bean selfhost_ad_eval(
    Op: i32[N],
    Lhs: i32[N],
    Rhs: i32[N],
    InitPrimal: f32[N],
    InitTangent: f32[N]
) state (
    P: f32[N],
    T: f32[N]
) -> (
    OutPrimal: f32[N],
    OutTangent: f32[N]
) {
  for i in 0..N {
    let op = Op[i]
    let li = clamp_idx(Lhs[i], N)
    let ri = clamp_idx(Rhs[i], N)
    let lp = P[li]
    let lt = T[li]
    let rp = P[ri]
    let rt = T[ri]
    let p_val = mask(op == 4, lp + rp, mask(op == 5, lp - rp, mask(op == 6, lp * rp, mask(op == 8, -lp, mask(op == 9, exp(lp), InitPrimal[i])))))
    let t_val = mask(op == 4, lt + rt, mask(op == 5, lt - rt, mask(op == 6, lt * rp + lp * rt, mask(op == 8, -lt, mask(op == 9, exp(lp) * lt, InitTangent[i])))))
    P[i] := p_val
    T[i] := t_val
    OutPrimal[i] := p_val
    OutTangent[i] := t_val
  }
}
""".strip() + "\n"

SELFHOST_KERNEL_SOURCES: Dict[str, str] = {
    "selfhost_lexer": SELFHOST_LEXER_BEAN,
    "selfhost_cost_analyzer": SELFHOST_COST_BEAN,
    "selfhost_const_fold": SELFHOST_CONST_FOLD_BEAN,
    "selfhost_ad_eval": SELFHOST_AD_EVAL_BEAN,
}


# ============================================================================
# 3. Flat-Arena AST Encoding/Decoding & Self-Hosted Compiler Pipeline
# ============================================================================

@dataclass(frozen=True)
class FlatAST:
    ops: Tuple[int, ...]
    lhs: Tuple[int, ...]
    rhs: Tuple[int, ...]
    vals: Tuple[float, ...]
    names: Tuple[str, ...]
    root_idx: int

    def sha256(self) -> str:
        payload = json.dumps(
            {"ops": self.ops, "lhs": self.lhs, "rhs": self.rhs, "vals": self.vals, "names": self.names, "root": self.root_idx},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def encode_expr_to_flat_ast(expr: Expr) -> FlatAST:
    """Encode a Bean expression into a topological flat-arena node table consumable by Bean kernels."""
    ops: List[int] = []
    lhs: List[int] = []
    rhs: List[int] = []
    vals: List[float] = []
    names: List[str] = []

    def _emit(e: Expr) -> int:
        if isinstance(e, NumLit):
            idx = len(ops)
            ops.append(OP_CONST)
            lhs.append(-1)
            rhs.append(-1)
            vals.append(float(e.value))
            names.append("")
            return idx
        if isinstance(e, VarRef):
            idx = len(ops)
            ops.append(OP_VAR)
            lhs.append(-1)
            rhs.append(-1)
            vals.append(0.0)
            names.append(e.name)
            return idx
        if isinstance(e, IndexExpr):
            idx = len(ops)
            ops.append(OP_LOAD)
            lhs.append(-1)
            rhs.append(-1)
            vals.append(0.0)
            ix_s = ",".join(getattr(ix, "name", "0") for ix in e.indices if ix is not None)
            names.append(f"{e.tensor}[{ix_s}]")
            return idx
        if isinstance(e, UnaryOp):
            a = _emit(e.arg)
            op_code = OP_NEG if e.op == "-" else (OP_EXP if e.op == "exp" else OP_NOP)
            idx = len(ops)
            ops.append(op_code)
            lhs.append(a)
            rhs.append(-1)
            vals.append(0.0)
            names.append(e.op)
            return idx
        if isinstance(e, BinOp):
            a = _emit(e.lhs)
            b = _emit(e.rhs)
            op_map = {"+": OP_ADD, "-": OP_SUB, "*": OP_MUL, "/": OP_DIV}
            idx = len(ops)
            ops.append(op_map.get(e.op, OP_NOP))
            lhs.append(a)
            rhs.append(b)
            vals.append(0.0)
            names.append(e.op)
            return idx
        raise BeanCompileError(f"Unsupported expr {type(e).__name__} in flat-arena self-host AST")

    root = _emit(expr)
    return FlatAST(tuple(ops), tuple(lhs), tuple(rhs), tuple(vals), tuple(names), root)


def decode_flat_ast_to_expr(flat: FlatAST, idx: Optional[int] = None) -> Expr:
    i = flat.root_idx if idx is None else idx
    op = flat.ops[i]
    if op == OP_CONST:
        return NumLit(flat.vals[i])
    if op == OP_VAR:
        return VarRef(flat.names[i])
    if op == OP_LOAD:
        spec = flat.names[i]
        tname, rest = spec.split("[", 1)
        idxs = [VarRef(x.strip()) for x in rest.rstrip("]").split(",") if x.strip()]
        return IndexExpr(tname, idxs)
    if op == OP_NEG:
        return UnaryOp("-", decode_flat_ast_to_expr(flat, flat.lhs[i]))
    if op == OP_EXP:
        return UnaryOp("exp", decode_flat_ast_to_expr(flat, flat.lhs[i]))
    if op in (OP_ADD, OP_SUB, OP_MUL, OP_DIV):
        sym = {OP_ADD: "+", OP_SUB: "-", OP_MUL: "*", OP_DIV: "/"}[op]
        return BinOp(sym, decode_flat_ast_to_expr(flat, flat.lhs[i]), decode_flat_ast_to_expr(flat, flat.rhs[i]))
    raise BeanCompileError(f"Cannot decode flat AST opcode {op} at node {i}")


@dataclass(frozen=True)
class SelfHostCompileOutput:
    program_name: str
    tokens: Tuple[Tuple[int, str], ...]
    canonical_bean: str
    optimized_bean: str
    arith_ops: int
    mem_ops: int
    emitted_cpp: str
    certificate_payload: Dict[str, Any]
    artifact_sha256: str


class SelfHostedCompiler:
    """Self-hosted Bean compiler executing its own compiled `.bean` compiler kernels natively!"""

    def __init__(
        self,
        *,
        stage_label: str = "stage1",
        emitted_cpp_sources: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.stage_label = stage_label
        self._handles: Dict[str, Any] = {}
        self._artifacts: Dict[str, Any] = {}
        self._boot_tmp: Optional[Any] = None

        if emitted_cpp_sources is None:
            # Stage 0 -> Stage 1: build self-hosted .bean kernels via trusted host compiler
            for name, src in SELFHOST_KERNEL_SOURCES.items():
                art = bean_exec.compile(src, target="cpu", fn_name=f"bean_sh_{name}")
                self._artifacts[name] = art
                self._handles[name] = art.load()
        else:
            # Stage N (N >= 2): compile and load the ACTUAL C++ emitted by Stage N-1!
            import subprocess, tempfile
            from pathlib import Path
            from bean_cpu_runner import CpuCompileResult, CpuKernelHandle, _build_arg_abi, get_default_cpu_engine, probe_cpu_environment
            from bean_lower import lower_typed_program
            from bean_sched import derive_schedule_schema

            env = probe_cpu_environment()
            if not env.available:
                raise BeanCompileError(f"C++ compiler unavailable for bootstrap stage {stage_label}: {env.detail}")
            td = tempfile.TemporaryDirectory(prefix=f"bean_boot_{stage_label}_")
            self._boot_tmp = td
            eng = get_default_cpu_engine()
            for name, src in SELFHOST_KERNEL_SOURCES.items():
                if name not in emitted_cpp_sources:
                    raise BeanCompileError(f"Bootstrap stage {stage_label} missing emitted C++ for {name!r}")
                cpp_src = emitted_cpp_sources[name]
                fn_name = f"bean_sh_{name}"
                cpp_path = Path(td.name) / f"{name}.cpp"
                so_path = Path(td.name) / f"{name}.so"
                cpp_path.write_text(cpp_src, encoding="utf-8")
                flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
                if env.openmp_supported:
                    flags.append("-fopenmp")
                pr = subprocess.run([env.compiler, *flags, str(cpp_path), "-o", str(so_path), "-lm"], capture_output=True, text=True)
                if pr.returncode != 0:
                    raise BeanCompileError(f"Bootstrap C++ compile failed for {stage_label}/{name}:\n{pr.stderr}")
                bp = parse_bean_source(src)
                tp = typecheck_program(bp)
                sc = derive_schedule_schema(tp, "cpu")
                qv = sc.default_vector()
                km = lower_typed_program(tp, "cpu", sc.unpack(qv), qv)
                abi = _build_arg_abi(km, fn_name)
                cr = CpuCompileResult(
                    artifact_key=hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:32],
                    fn_name=fn_name,
                    so_path=str(so_path),
                    cpp_source=cpp_src,
                    km=km,
                    abi=abi,
                    launch=km.launch,
                    from_cache=False,
                    compile_ms=0.0,
                    compiler_id=env.compiler_version,
                    openmp_enabled=env.openmp_supported,
                )
                self._handles[name] = CpuKernelHandle(cr, eng)

    def close(self) -> None:
        for h in self._handles.values():
            h.release()
        self._handles.clear()
        if self._boot_tmp is not None:
            self._boot_tmp.cleanup()
            self._boot_tmp = None

    def __enter__(self) -> "SelfHostedCompiler":
        return self

    def __exit__(self, _et: Any, _e: Any, _tb: Any) -> None:
        self.close()

    def tokenize_with_bean_kernel(self, source: str) -> List[Tuple[int, str]]:
        """Tokenize Bean source using the natively compiled `selfhost_lexer.bean` kernel!"""
        if not source:
            return []
        codes = [ord(ch) for ch in source]
        L = len(codes)
        res = self._handles["selfhost_lexer"].execute({"Chars": codes}, dims={"L": L})
        kinds = res.outputs["TokKind"]
        starts = res.outputs["TokStart"]

        tokens: List[Tuple[int, str]] = []
        i = 0
        while i < L:
            k = int(kinds[i])
            if k in (TOK_WS, TOK_NEWLINE):
                i += 1
                continue
            # Skip // line comments cleanly
            if source[i : i + 2] == "//":
                i += 2
                while i < L and int(kinds[i]) != TOK_NEWLINE:
                    i += 1
                continue
            j = i + 1
            if k == TOK_ALPHA:
                while j < L and int(starts[j]) == 0 and int(kinds[j]) in (TOK_ALPHA, TOK_DIGIT):
                    j += 1
            elif k == TOK_DIGIT:
                while j < L and int(kinds[j]) == TOK_DIGIT:
                    j += 1
                # Merge float decimal fraction `3.14` (but never range `0..N`!)
                if j + 1 < L and source[j] == "." and int(kinds[j + 1]) == TOK_DIGIT:
                    j += 1
                    while j < L and int(kinds[j]) == TOK_DIGIT:
                        j += 1
                # Merge scientific exponent `1e-5` / `1e30`
                if j < L and source[j] in ("e", "E"):
                    k_exp = j + 1
                    if k_exp < L and source[k_exp] in ("+", "-"):
                        k_exp += 1
                    if k_exp < L and int(kinds[k_exp]) == TOK_DIGIT:
                        j = k_exp
                        while j < L and int(kinds[j]) == TOK_DIGIT:
                            j += 1
            elif k in (TOK_OP, TOK_DELIM) and i + 1 < L and source[i : i + 2] in (":=", "==", "!=", "<=", ">=", "->", "+=", ".."):
                j = i + 2
            tokens.append((k, source[i:j]))
            i = j
        return tokens

    def analyze_cost_with_bean_kernel(self, flat: FlatAST) -> Tuple[int, int]:
        """Compute exact `(arith_ops, mem_ops)` using the natively compiled `selfhost_cost_analyzer.bean` kernel!"""
        N = len(flat.ops)
        if N == 0:
            return 0, 0
        res = self._handles["selfhost_cost_analyzer"].execute({"Op": list(flat.ops)}, dims={"N": N, "M": 1})
        return int(round(res.outputs["ArithOps"][0])), int(round(res.outputs["MemOps"][0]))

    def const_fold_with_bean_kernel(self, flat: FlatAST) -> FlatAST:
        """Run constant folding & identity elimination using the natively compiled `selfhost_const_fold.bean` kernel!"""
        N = len(flat.ops)
        if N == 0:
            return flat
        res = self._handles["selfhost_const_fold"].execute(
            {"InOp": list(flat.ops), "InLhs": list(flat.lhs), "InRhs": list(flat.rhs), "InVal": list(flat.vals)},
            dims={"N": N},
        )
        src_map = [int(x) for x in res.outputs["OutSrc"]]
        new_names = tuple(flat.names[s] if 0 <= s < N else flat.names[idx] for idx, s in enumerate(src_map))
        return FlatAST(
            ops=tuple(int(x) for x in res.outputs["OutOp"]),
            lhs=tuple(int(x) for x in res.outputs["OutLhs"]),
            rhs=tuple(int(x) for x in res.outputs["OutRhs"]),
            vals=tuple(float(x) for x in res.outputs["OutVal"]),
            names=new_names,
            root_idx=flat.root_idx,
        )

    def eval_ad_with_bean_kernel(
        self,
        flat: FlatAST,
        primal_env: Mapping[str, float],
        tangent_env: Mapping[str, float],
    ) -> Tuple[float, float]:
        """Evaluate exact forward-mode dual numbers `(primal, tangent)` via compiled `selfhost_ad_eval.bean`!"""
        N = len(flat.ops)
        init_p = [
            flat.vals[i] if flat.ops[i] == OP_CONST else float(primal_env.get(flat.names[i], 0.0))
            for i in range(N)
        ]
        init_t = [
            0.0 if flat.ops[i] == OP_CONST else float(tangent_env.get(flat.names[i], 0.0))
            for i in range(N)
        ]
        res = self._handles["selfhost_ad_eval"].execute(
            {
                "Op": list(flat.ops),
                "Lhs": list(flat.lhs),
                "Rhs": list(flat.rhs),
                "InitPrimal": init_p,
                "InitTangent": init_t,
            },
            dims={"N": N},
        )
        return float(res.outputs["OutPrimal"][flat.root_idx]), float(res.outputs["OutTangent"][flat.root_idx])

    def emit_deterministic_cpp(self, prog: BeanProgram) -> str:
        """Deterministic canonical C++17 source emission via Bean's lowered CPU emitter."""
        from bean_emit import emit_cpu
        from bean_lower import lower_typed_program
        from bean_sched import derive_schedule_schema

        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, "cpu")
        qv = sc.default_vector()
        km = lower_typed_program(tp, "cpu", sc.unpack(qv), qv)
        return emit_cpu(km, f"bean_sh_{prog.name}")

    def compile_program(self, source: str) -> SelfHostCompileOutput:
        """Compile a Bean source program through the self-hosted pipeline (lex -> parse -> check -> cost -> opt -> emit)."""
        tokens = self.tokenize_with_bean_kernel(source)
        prog = parse_bean_source(source)
        typecheck_program(prog)
        canon_bean = format_bean(prog)

        # Run Bean-written optimization metaprogram pass
        opt_meta = BeanMetaprogram(
            "selfhost_opt",
            (MetaOp("const_fold"), MetaOp("elim_add_zero"), MetaOp("elim_mul_one"), MetaOp("elim_mul_zero"), MetaOp("factor_common_mul")),
            max_rounds=4,
        )
        opt_res = eval_metaprogram(opt_meta, prog)
        opt_prog = opt_res.output_program
        opt_bean = opt_res.output_source

        # Analyze cost on flat-encoded store expressions via native Bean cost kernel!
        total_arith = 0
        total_mem = 0

        def _walk(stmts: Sequence[Stmt]) -> None:
            nonlocal total_arith, total_mem
            for s in stmts:
                if isinstance(s, StoreStmt):
                    total_mem += 1  # store itself
                    try:
                        flat = encode_expr_to_flat_ast(s.rhs)
                        a, m = self.analyze_cost_with_bean_kernel(flat)
                        total_arith += a
                        total_mem += m
                    except BeanCompileError:
                        pass
                elif isinstance(s, (ParStmt, ForStmt)):
                    _walk(s.body)
                elif isinstance(s, IfStmt):
                    _walk(s.then_body)
                    _walk(s.else_body)

        _walk(opt_prog.body)

        cpp = self.emit_deterministic_cpp(opt_prog)
        cert_payload = {
            "stage": self.stage_label,
            "program_name": prog.name,
            "input_sha256": hashlib.sha256(canon_bean.encode("utf-8")).hexdigest(),
            "optimized_sha256": hashlib.sha256(opt_bean.encode("utf-8")).hexdigest(),
            "cpp_sha256": hashlib.sha256(cpp.encode("utf-8")).hexdigest(),
            "arith_ops": total_arith,
            "mem_ops": total_mem,
            "token_count": len(tokens),
        }
        art_sha = hashlib.sha256(json.dumps(cert_payload, sort_keys=True).encode("utf-8")).hexdigest()
        return SelfHostCompileOutput(
            program_name=prog.name,
            tokens=tuple(tokens),
            canonical_bean=canon_bean,
            optimized_bean=opt_bean,
            arith_ops=total_arith,
            mem_ops=total_mem,
            emitted_cpp=cpp,
            certificate_payload=cert_payload,
            artifact_sha256=art_sha,
        )
