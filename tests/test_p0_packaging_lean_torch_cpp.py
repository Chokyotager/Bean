#!/usr/bin/env python3
"""P0 Verification Suite:
  1. Wheel & sdist packaging of `lean/` and `runtime/` resources (clean venv installs outside repo).
  2. Dynamic Lean workspace resolution (`lean_dir` arg > `BEAN_LEAN_DIR` > packaged resources).
  3. Modern PyTorch C++17 / C++20 compatibility in `bean_bundle.export_cpp_torch_extension`
     (including real `TORCH_LIBRARY` compilation, loading, and GPU execution).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import venv
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bean_ast import BeanCompileError, parse_bean_source
from bean_bundle import (
    build_default_pareto_archive,
    export_cpp_torch_extension,
    resolve_torch_cpp_standard,
)
from bean_emit import emit_cpu
from bean_lean_runner import clear_lean_env_cache, resolve_lean_dir
from bean_lower import lower_typed_program
from bean_resources import (
    find_runtime_dir,
    find_runtime_file,
    prepare_lean_workspace,
)
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
import bean_verify_strict as bvs


SIMPLE_VEC_ADD_SRC = """
bean vec_add_p0(X: f32[N], Y: f32[N]) -> (Z: f32[N]) {
  par i in 0..N {
    Z[i] := X[i] + Y[i]
  }
}
"""

SIMPLE_SCALE_SRC = """
bean scale_p0(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := X[i] * 2.0 + 1.0
  }
}
"""


def _has_lake() -> bool:
    env_path = os.environ.get("PATH", "")
    elan_bin = str(Path.home() / ".elan" / "bin")
    if Path(elan_bin).is_dir() and elan_bin not in env_path:
        env_path = f"{elan_bin}:{env_path}"
    return shutil.which("lake", path=env_path) is not None


def _repo_lean_built() -> bool:
    return (ROOT / "lean" / ".lake" / "build" / "lib" / "lean" / "Bean" / "Verified.olean").is_file()


class TestP0DynamicLeanResolution(unittest.TestCase):
    """Verify dynamic Lean workspace resolution precedence & post-import env changes."""

    def setUp(self) -> None:
        self._orig_env = os.environ.get("BEAN_LEAN_DIR")

    def tearDown(self) -> None:
        if self._orig_env is None:
            os.environ.pop("BEAN_LEAN_DIR", None)
        else:
            os.environ["BEAN_LEAN_DIR"] = self._orig_env
        if "LEAN_DIR" in bvs.__dict__:
            del bvs.__dict__["LEAN_DIR"]
        clear_lean_env_cache()

    def test_precedence_and_post_import_env_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bean_lean_dyn_") as td:
            dir_a = Path(td) / "ws_a"
            dir_b = Path(td) / "ws_b"
            dir_a.mkdir()
            dir_b.mkdir()

            # 1. Changing BEAN_LEAN_DIR AFTER import immediately updates resolve_lean_dir and bvs.LEAN_DIR
            os.environ["BEAN_LEAN_DIR"] = str(dir_a)
            self.assertEqual(resolve_lean_dir(), dir_a.resolve())
            self.assertEqual(bvs.resolve_lean_dir(), dir_a.resolve())
            self.assertEqual(bvs.LEAN_DIR, dir_a.resolve())

            os.environ["BEAN_LEAN_DIR"] = str(dir_b)
            self.assertEqual(resolve_lean_dir(), dir_b.resolve())
            self.assertEqual(bvs.resolve_lean_dir(), dir_b.resolve())
            self.assertEqual(bvs.LEAN_DIR, dir_b.resolve())

            # 2. Explicit lean_dir argument overrides BEAN_LEAN_DIR
            self.assertEqual(resolve_lean_dir(dir_a), dir_a.resolve())
            self.assertEqual(bvs.resolve_lean_dir(dir_a), dir_a.resolve())

            # 3. Unsetting BEAN_LEAN_DIR falls back cleanly to packaged resources or repo checkout
            os.environ.pop("BEAN_LEAN_DIR", None)
            fallback = bvs.resolve_lean_dir()
            self.assertTrue((fallback / "lakefile.toml").is_file())

    def test_verify_ml_strict_respects_post_import_env_and_explicit_lean_dir(self) -> None:
        if not (_has_lake() and _repo_lean_built()):
            self.skipTest("Built local Lean 4 workspace required")

        prog = parse_bean_source(SIMPLE_VEC_ADD_SRC)
        tp = typecheck_program(prog)
        sch = derive_schedule_schema(tp, target="cpu")
        q = sch.default_vector()
        km = lower_typed_program(tp, "cpu", sch.unpack(q), q)
        cpu_code = emit_cpu(km, prog.name)

        with tempfile.TemporaryDirectory(prefix="bean_strict_dyn_") as td:
            empty_dir = Path(td) / "empty_ws"
            empty_dir.mkdir()

            # Point BEAN_LEAN_DIR at empty dir AFTER import -> MUST fail closed
            os.environ["BEAN_LEAN_DIR"] = str(empty_dir)
            r_fail = bvs.verify_ml_strict(prog, km, cpu_code, kernel_name=prog.name)
            self.assertFalse(r_fail.ok)
            self.assertIn(str(empty_dir.resolve()), r_fail.error)

            # Explicit lean_dir pointing at valid built workspace MUST override invalid BEAN_LEAN_DIR
            r_override = bvs.verify_ml_strict(
                prog, km, cpu_code, kernel_name=prog.name, lean_dir=ROOT / "lean"
            )
            self.assertTrue(r_override.ok, r_override.error)

            # Point BEAN_LEAN_DIR at valid built workspace -> succeeds without explicit arg
            os.environ["BEAN_LEAN_DIR"] = str(ROOT / "lean")
            r_env_ok = bvs.verify_ml_strict(prog, km, cpu_code, kernel_name=prog.name)
            self.assertTrue(r_env_ok.ok, r_env_ok.error)

            # Explicit invalid lean_dir overrides valid BEAN_LEAN_DIR -> fails closed
            r_explicit_bad = bvs.verify_ml_strict(
                prog, km, cpu_code, kernel_name=prog.name, lean_dir=empty_dir
            )
            self.assertFalse(r_explicit_bad.ok)

    def test_independent_prepared_workspace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bean_ws_prep_") as td:
            ws = prepare_lean_workspace(Path(td) / "isolated_lean", build=False)
            self.assertTrue((ws / "lakefile.toml").is_file())
            self.assertTrue((ws / "lake-manifest.json").is_file())
            self.assertTrue((ws / "lean-toolchain").is_file())
            self.assertTrue((ws / "Bean.lean").is_file())
            self.assertTrue((ws / "Bean" / "Verified.lean").is_file())
            self.assertTrue((ws / "Bean" / "Verified" / "EndToEnd.lean").is_file())
            self.assertFalse((ws / ".lake").exists())

        rt_dir = find_runtime_dir()
        self.assertTrue((rt_dir / "bean_run_cpu.cpp").is_file())
        self.assertTrue(find_runtime_file("bean_verify.py").is_file())


class TestP0TorchCppStandard(unittest.TestCase):
    """Verify automatic and overridden C++17 / C++20 selection and real TORCH_LIBRARY build."""

    def setUp(self) -> None:
        self._orig_std_env = os.environ.get("BEAN_TORCH_CPP_STANDARD")
        os.environ.pop("BEAN_TORCH_CPP_STANDARD", None)

    def tearDown(self) -> None:
        if self._orig_std_env is None:
            os.environ.pop("BEAN_TORCH_CPP_STANDARD", None)
        else:
            os.environ["BEAN_TORCH_CPP_STANDARD"] = self._orig_std_env

    def test_cpp_standard_selection_and_overrides(self) -> None:
        # 1. Explicit ATen.h C++20 probe (simulating PyTorch 2.14.0+cu130)
        with tempfile.TemporaryDirectory(prefix="bean_aten20_") as td:
            aten = Path(td) / "ATen" / "ATen.h"
            aten.parent.mkdir(parents=True)
            aten.write_text(
                "#pragma once\n"
                "#if (defined(_MSVC_LANG) && _MSVC_LANG < 202002L) || "
                "(!defined(_MSVC_LANG) && __cplusplus < 202002L)\n"
                "#error C++20 or later compatible compiler is required to use ATen.\n"
                "#endif\n",
                encoding="utf-8",
            )
            sel = resolve_torch_cpp_standard("auto", torch_include_dir=td, check_compilers=False)
            self.assertEqual(sel.standard, "c++20")
            self.assertEqual(sel.numeric, 20)
            self.assertEqual(sel.source, "torch_header_probe")

        # 2. Explicit ATen.h C++17 probe (older PyTorch 2.x)
        with tempfile.TemporaryDirectory(prefix="bean_aten17_") as td:
            aten = Path(td) / "ATen" / "ATen.h"
            aten.parent.mkdir(parents=True)
            aten.write_text(
                "#pragma once\n#if !defined(_MSC_VER) && __cplusplus < 201703L\n"
                "#error C++17 or later compatible compiler is required to use ATen.\n#endif\n",
                encoding="utf-8",
            )
            sel = resolve_torch_cpp_standard("auto", torch_include_dir=td, check_compilers=False)
            self.assertEqual(sel.standard, "c++17")
            self.assertEqual(sel.numeric, 17)
            self.assertEqual(sel.source, "torch_header_probe")

        # 3. Version-based detection
        sel_214 = resolve_torch_cpp_standard("auto", torch_version="2.14.0+cu130", check_compilers=False)
        self.assertEqual(sel_214.standard, "c++20")
        self.assertEqual(sel_214.source, "torch_version")

        sel_26 = resolve_torch_cpp_standard("auto", torch_version="2.6.0+cu124", check_compilers=False)
        self.assertEqual(sel_26.standard, "c++17")
        self.assertEqual(sel_26.source, "torch_version")

        # 4. Env var override & explicit arg precedence
        os.environ["BEAN_TORCH_CPP_STANDARD"] = "c++20"
        sel_env = resolve_torch_cpp_standard("auto", torch_version="2.6.0+cu124", check_compilers=False)
        self.assertEqual(sel_env.standard, "c++20")
        self.assertEqual(sel_env.source, "env_override")

        sel_arg = resolve_torch_cpp_standard("c++17", torch_version="2.14.0+cu130", check_compilers=False)
        self.assertEqual(sel_arg.standard, "c++17")
        self.assertEqual(sel_arg.source, "explicit_arg")

        # 5. Invalid standard fails closed with informative diagnostic
        with self.assertRaises(BeanCompileError) as ctx:
            resolve_torch_cpp_standard("c++11", check_compilers=False)
        self.assertIn("c++17", str(ctx.exception))
        self.assertIn("c++20", str(ctx.exception))

    def test_export_cpp_torch_extension_consistency_17_and_20(self) -> None:
        prog = parse_bean_source(SIMPLE_SCALE_SRC)
        archive = build_default_pareto_archive(prog, target="cuda", dtypes=["f32"])

        for std_req, exp_std, exp_num in (
            ("c++17", "c++17", "17"),
            ("c++20", "c++20", "20"),
            ("auto", "c++20", "20"),
        ):
            with self.subTest(std_req=std_req):
                with tempfile.TemporaryDirectory(prefix="bean_ext_std_") as td:
                    kw = {"torch_version": "2.14.0+cu130"} if std_req == "auto" else {}
                    art = export_cpp_torch_extension(archive, td, cpp_std=std_req, **kw)
                    self.assertEqual(art.cpp_standard, exp_std)
                    setup_txt = art.setup_py_path.read_text(encoding="utf-8")
                    cmake_txt = art.cmake_path.read_text(encoding="utf-8")
                    manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))

                    self.assertIn(f'_EXPORTED_CPP_STD = "{exp_std}"', setup_txt)
                    self.assertIn("BEAN_TORCH_CPP_STANDARD", setup_txt)
                    self.assertIn(f'set(BEAN_CXX_STANDARD "{exp_num}"', cmake_txt)
                    self.assertIn("set(CMAKE_CXX_STANDARD ${BEAN_CXX_STANDARD})", cmake_txt)
                    self.assertIn("set(CMAKE_CUDA_STANDARD ${BEAN_CXX_STANDARD})", cmake_txt)
                    self.assertEqual(manifest["cpp_torch_extension"]["cpp_standard"], exp_std)
                    self.assertEqual(manifest["cpp_torch_extension"]["cpp_standard_numeric"], int(exp_num))

    def test_real_torch_library_compile_load_and_execute_cpp17_and_cpp20(self) -> None:
        if shutil.which("nvcc") is None:
            self.skipTest("nvcc required for real TORCH_LIBRARY CUDA extension test")
        try:
            import torch
            if not torch.cuda.is_available():
                self.skipTest("CUDA GPU required for real TORCH_LIBRARY execution")
        except Exception:
            self.skipTest("PyTorch with CUDA required")

        prog = parse_bean_source(SIMPLE_SCALE_SRC)
        archive = build_default_pareto_archive(prog, target="cuda", dtypes=["f32"])

        for std_name in ("c++17", "c++20"):
            with self.subTest(cpp_std=std_name):
                bname = f"scale_p0_{std_name.replace('+', 'p')}"
                with tempfile.TemporaryDirectory(prefix=f"bean_torch_build_{bname}_") as td:
                    art = export_cpp_torch_extension(archive, td, bundle_name=bname, cpp_std=std_name)
                    # Build via generated setup.py using the exact host + nvcc flags
                    env = dict(os.environ)
                    maj, mn = torch.cuda.get_device_capability(0)
                    env["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{mn}"
                    pr = subprocess.run(
                        [sys.executable, "setup.py", "build_ext", "--inplace"],
                        cwd=str(td),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=240,
                    )
                    self.assertEqual(
                        pr.returncode,
                        0,
                        f"setup.py build_ext failed for {std_name}:\nSTDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}",
                    )
                    so_files = list(Path(td).glob(f"{art.torch_namespace}_ext*.so"))
                    self.assertTrue(so_files, f"Expected compiled .so in {td}")

                    # Load the TORCH_LIBRARY shared object and execute both CUDA and Meta ops!
                    torch.ops.load_library(str(so_files[0]))
                    op_ns = getattr(torch.ops, art.torch_namespace)
                    op_fn = getattr(op_ns, "scale_p0")

                    x_meta = torch.empty((128,), device="meta", dtype=torch.float32)
                    y_meta = op_fn(x_meta)
                    self.assertEqual(tuple(y_meta.shape), (128,))
                    self.assertEqual(y_meta.device.type, "meta")

                    x = torch.randn((257,), device="cuda", dtype=torch.float32)
                    y = op_fn(x)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(y, x * 2.0 + 1.0, atol=1e-5, rtol=1e-5)


class TestP0WheelAndSdistPackaging(unittest.TestCase):
    """Build wheel and sdist, audit contents, and test clean venv installations outside the repo."""

    def test_wheel_and_sdist_build_and_clean_venv_install_outside_repo(self) -> None:
        try:
            import setuptools.build_meta as bm  # noqa: F401
        except Exception:
            self.skipTest("setuptools.build_meta required to build wheel/sdist")

        with tempfile.TemporaryDirectory(prefix="bean_dist_test_") as td:
            td_p = Path(td)
            dist_dir = td_p / "dist"
            dist_dir.mkdir()

            # Build wheel & sdist from a clean copy of the repo (so we don't dirty repo build/ or egg-info/)
            build_cmd = [
                sys.executable,
                "-c",
                (
                    "import setuptools.build_meta as bm, sys; "
                    "out = sys.argv[1]; "
                    "w = bm.build_wheel(out); "
                    "s = bm.build_sdist(out); "
                    "print('WHEEL=' + w); print('SDIST=' + s)"
                ),
                str(dist_dir),
            ]
            # Copy repo sources without .lake/build/.git to avoid mutating the working tree
            stage_src = td_p / "stage_repo"
            shutil.copytree(
                ROOT,
                stage_src,
                ignore=shutil.ignore_patterns(".git", ".lake", "build", "dist", "out", "__pycache__", "*.egg-info", "*.pyc"),
            )
            r_build = subprocess.run(build_cmd, cwd=str(stage_src), capture_output=True, text=True, timeout=180)
            self.assertEqual(r_build.returncode, 0, f"Package build failed:\n{r_build.stdout}\n{r_build.stderr}")

            whls = list(dist_dir.glob("*.whl"))
            sdists = list(dist_dir.glob("*.tar.gz"))
            self.assertEqual(len(whls), 1)
            self.assertEqual(len(sdists), 1)
            whl_path, sdist_path = whls[0], sdists[0]

            # 1. Inspect wheel archive contents
            with zipfile.ZipFile(whl_path) as zf:
                wnames = set(zf.namelist())
                for req in (
                    "bean_resources/lean/lean-toolchain",
                    "bean_resources/lean/lakefile.toml",
                    "bean_resources/lean/lake-manifest.json",
                    "bean_resources/lean/Bean.lean",
                    "bean_resources/lean/Bean/Verified.lean",
                    "bean_resources/lean/Bean/Verified/EndToEnd.lean",
                    "bean_resources/lean/Bean/Verified/OptSound.lean",
                    "bean_resources/runtime/bean_run_cpu.cpp",
                    "bean_resources/runtime/bean_run_cuda.cu",
                    "bean_resources/runtime/bean_run_rocm.cpp",
                    "bean_resources/runtime/bean_alg_vm.cu",
                    "bean_resources/runtime/bean_alg_vm_rocm.cpp",
                    "bean_resources/runtime/bean_verify.py",
                ):
                    self.assertIn(req, wnames, f"Missing required wheel resource: {req}")
                for name in wnames:
                    for forbidden in (".lake/", ".olean", "__pycache__/", ".pyc", ".cubin"):
                        self.assertNotIn(forbidden, name, f"Forbidden artifact leaked into wheel: {name}")

            # 2. Inspect sdist archive contents
            with tarfile.open(sdist_path, "r:gz") as tf:
                snames = tf.getnames()
                self.assertTrue(any(n.endswith("/lean/lakefile.toml") for n in snames))
                self.assertTrue(any(n.endswith("/lean/lean-toolchain") for n in snames))
                self.assertTrue(any(n.endswith("/lean/Bean/Verified/EndToEnd.lean") for n in snames))
                self.assertTrue(any(n.endswith("/runtime/bean_run_cpu.cpp") for n in snames))
                self.assertTrue(any(n.endswith("/runtime/bean_verify.py") for n in snames))
                for name in snames:
                    for forbidden in (".lake/", ".olean", "__pycache__/", ".pyc", ".cubin"):
                        self.assertNotIn(forbidden, name, f"Forbidden artifact leaked into sdist: {name}")

            # 3. Install BOTH wheel and sdist into clean isolated venvs and verify OUTSIDE the repo!
            for kind, artifact in (("wheel", whl_path), ("sdist", sdist_path)):
                with self.subTest(install_kind=kind):
                    venv_dir = td_p / f"venv_{kind}"
                    venv.create(venv_dir, with_pip=False, symlinks=True)
                    vpy = venv_dir / "bin" / "python"
                    # Install artifact into the clean venv (for sdist, first build wheel from the
                    # sdist using host setuptools so the test stays 100% offline with zero network)
                    install_target = artifact
                    if kind == "sdist":
                        sdist_whl_dir = td_p / "sdist_built_wheel"
                        sdist_whl_dir.mkdir(exist_ok=True)
                        r_sw = subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "pip",
                                "wheel",
                                "--no-deps",
                                "--no-build-isolation",
                                "-w",
                                str(sdist_whl_dir),
                                str(artifact),
                            ],
                            cwd=str(td_p),
                            capture_output=True,
                            text=True,
                            timeout=180,
                        )
                        self.assertEqual(
                            r_sw.returncode,
                            0,
                            f"Building wheel from sdist failed:\n{r_sw.stdout}\n{r_sw.stderr}",
                        )
                        built_whls = list(sdist_whl_dir.glob("*.whl"))
                        self.assertEqual(len(built_whls), 1)
                        install_target = built_whls[0]

                    r_inst = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "--python",
                            str(vpy),
                            "install",
                            "--no-deps",
                            str(install_target),
                        ],
                        cwd=str(td_p),
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    self.assertEqual(
                        r_inst.returncode,
                        0,
                        f"pip install ({kind}) failed:\n{r_inst.stdout}\n{r_inst.stderr}",
                    )

                    # Run verification script from an isolated empty working dir outside the repo
                    run_cwd = td_p / f"run_{kind}"
                    run_cwd.mkdir()
                    probe_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "BEAN_LEAN_DIR", "BEAN_RUNTIME_DIR")}
                    elan_bin = str(Path.home() / ".elan" / "bin")
                    if Path(elan_bin).is_dir() and elan_bin not in probe_env.get("PATH", ""):
                        probe_env["PATH"] = f"{elan_bin}:{probe_env.get('PATH', '')}"

                    # Also test formal verification if Lean is available (reuse repo .lake/build olean cache
                    # copied into the wheel-materialized workspace OR fresh lake build on wheel only if fast)
                    probe_script = f"""
import os, sys
from pathlib import Path
import bean_resources
from bean_lean_runner import resolve_lean_dir
import bean_verify_strict as bvs
from bean_ast import parse_bean_source
from bean_typecheck import typecheck_program
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_emit import emit_cpu

repo_root = Path({str(ROOT)!r}).resolve()
pkg_lean = bean_resources.get_packaged_lean_dir()
pkg_rt = bean_resources.get_packaged_runtime_dir()
assert pkg_lean is not None and pkg_lean.is_dir(), f"Missing packaged lean dir: {{pkg_lean}}"
assert pkg_rt is not None and pkg_rt.is_dir(), f"Missing packaged runtime dir: {{pkg_rt}}"
assert repo_root not in pkg_lean.parents and pkg_lean != repo_root, f"Resolved inside repo! {{pkg_lean}}"
assert repo_root not in pkg_rt.parents and pkg_rt != repo_root, f"Resolved inside repo! {{pkg_rt}}"
assert resolve_lean_dir() == pkg_lean, f"Expected packaged lean dir, got {{resolve_lean_dir()}}"
assert bvs.LEAN_DIR == pkg_lean, f"Expected bvs.LEAN_DIR == pkg_lean, got {{bvs.LEAN_DIR}}"
assert (pkg_lean / "lean-toolchain").is_file()
assert (pkg_lean / "lakefile.toml").is_file()
assert (pkg_lean / "lake-manifest.json").is_file()
assert (pkg_lean / "Bean" / "Verified" / "EndToEnd.lean").is_file()
assert (pkg_rt / "bean_run_cpu.cpp").is_file()
assert (pkg_rt / "bean_verify.py").is_file()

# Compile a Bean program to CPU C++ cleanly outside repo
src = {SIMPLE_VEC_ADD_SRC!r}
prog = parse_bean_source(src)
tp = typecheck_program(prog)
sch = derive_schedule_schema(tp, target="cpu")
q = sch.default_vector()
km = lower_typed_program(tp, "cpu", sch.unpack(q), q)
cpu_code = emit_cpu(km, prog.name)
assert "void vec_add_p0(" in cpu_code

# Materialize an independent writable Lean workspace from packaged resources
ws = bean_resources.prepare_lean_workspace(Path.cwd() / "lean_ws", build=False)
assert (ws / "lakefile.toml").is_file()
assert (ws / "Bean" / "Verified" / "EndToEnd.lean").is_file()

# Verify dynamic BEAN_LEAN_DIR change after import
os.environ["BEAN_LEAN_DIR"] = str(ws)
assert bvs.LEAN_DIR == ws.resolve()
print("CLEAN_INSTALL_OK", "{kind}", str(pkg_lean), str(pkg_rt))
"""
                    r_probe = subprocess.run(
                        [str(vpy), "-c", probe_script],
                        cwd=str(run_cwd),
                        env=probe_env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(
                        r_probe.returncode,
                        0,
                        f"Clean {kind} venv check failed:\nSTDOUT:\n{r_probe.stdout}\nSTDERR:\n{r_probe.stderr}",
                    )
                    self.assertIn(f"CLEAN_INSTALL_OK {kind}", r_probe.stdout)

                    # Also verify CLI `beanc compile` works from the installed venv outside the repo
                    bean_file = run_cwd / "test_vec.bean"
                    bean_file.write_text(SIMPLE_VEC_ADD_SRC, encoding="utf-8")
                    beanc_bin = venv_dir / "bin" / "beanc"
                    r_cli = subprocess.run(
                        [str(beanc_bin), "compile", str(bean_file), "--targets", "cpu", "--out-dir", str(run_cwd / "out_cpu")],
                        cwd=str(run_cwd),
                        env=probe_env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(r_cli.returncode, 0, f"beanc CLI ({kind}) failed:\n{r_cli.stdout}\n{r_cli.stderr}")

                    # Real Lean 4 formal verification from the wheel/sdist-installed venv!
                    if _has_lake() and kind == "wheel":
                        lean_verify_script = f"""
import os
from pathlib import Path
import bean_resources
import bean_verify_strict as bvs
from bean_ast import parse_bean_source
from bean_typecheck import typecheck_program
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_emit import emit_cpu

ws = bean_resources.prepare_lean_workspace(
    Path.cwd() / "built_lean_ws",
    build=True,
    targets=("Bean", "Bean.Verified"),
    timeout_s=300.0,
)
prog = parse_bean_source({SIMPLE_VEC_ADD_SRC!r})
tp = typecheck_program(prog)
sch = derive_schedule_schema(tp, target="cpu")
q = sch.default_vector()
km = lower_typed_program(tp, "cpu", sch.unpack(q), q)
cpu_code = emit_cpu(km, prog.name)
res = bvs.verify_ml_strict(prog, km, cpu_code, kernel_name=prog.name, lean_dir=ws)
assert res.ok, f"Wheel strict verification failed: {{res.error}}"
assert "sorryAx" not in res.axioms
print("WHEEL_LEAN_STRICT_OK", res.theorem_name, res.axioms)
"""
                        r_lean = subprocess.run(
                            [str(vpy), "-c", lean_verify_script],
                            cwd=str(run_cwd),
                            env=probe_env,
                            capture_output=True,
                            text=True,
                            timeout=360,
                        )
                        self.assertEqual(
                            r_lean.returncode,
                            0,
                            f"Wheel Lean strict verification failed:\nSTDOUT:\n{r_lean.stdout}\nSTDERR:\n{r_lean.stderr}",
                        )
                        self.assertIn("WHEEL_LEAN_STRICT_OK", r_lean.stdout)


if __name__ == "__main__":
    unittest.main()
