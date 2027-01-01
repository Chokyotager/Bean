"""Packaged resource resolution and workspace provisioning for Bean (`lean/` & `runtime/`).

Pure Python stdlib (zero third-party dependencies). Resolves Lean 4 sources,
Lake configuration, toolchain metadata, and C++/CUDA/ROCm runtime sources
independently of any repository directory structure, supporting:
  - Installed wheels (`site-packages/bean_resources/{lean,runtime}`)
  - Installed sdists and editable installs
  - Direct source checkouts (`<repo>/{lean,runtime}`)
  - Explicit environment overrides (`BEAN_LEAN_DIR`, `BEAN_RUNTIME_DIR`)
"""

from __future__ import annotations

import hashlib
from importlib import resources as importlib_resources
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple, Union

_LEAN_ROOT_FILES: Tuple[str, ...] = (
    "lean-toolchain",
    "lakefile.toml",
    "lake-manifest.json",
    "Bean.lean",
)

_LEAN_EXCLUDED_DIRS = frozenset({".lake", "__pycache__", ".git", "build"})
_RUNTIME_ALLOWED_SUFFIXES = frozenset({".cu", ".cpp", ".c", ".h", ".hpp", ".cuh", ".py"})


def _is_valid_lean_dir(path: Optional[Path]) -> bool:
    if path is None or not path.is_dir():
        return False
    return (path / "lakefile.toml").is_file() or (path / "lakefile.lean").is_file()


def _is_valid_runtime_dir(path: Optional[Path]) -> bool:
    if path is None or not path.is_dir():
        return False
    return (
        (path / "bean_run_cpu.cpp").is_file()
        or (path / "bean_verify.py").is_file()
        or (path / "bean_run_cuda.cu").is_file()
    )


def _package_resource_subdir(subdir: str) -> Optional[Path]:
    """Return the filesystem path of a packaged subdirectory inside `bean_resources`, if present."""
    try:
        traversable = importlib_resources.files("bean_resources").joinpath(subdir)
        cand = Path(str(traversable))
        if cand.is_dir():
            return cand.resolve()
    except Exception:
        pass
    local = Path(__file__).resolve().parent / subdir
    if local.is_dir():
        return local.resolve()
    return None


def get_packaged_lean_dir() -> Optional[Path]:
    """Return the installed package's `lean/` resource directory if present and valid."""
    cand = _package_resource_subdir("lean")
    if _is_valid_lean_dir(cand):
        return cand
    return None


def get_packaged_runtime_dir() -> Optional[Path]:
    """Return the installed package's `runtime/` resource directory if present and valid."""
    cand = _package_resource_subdir("runtime")
    if _is_valid_runtime_dir(cand):
        return cand
    return None


def _repo_root_from_anchor(anchor: Optional[Union[str, Path]] = None) -> Path:
    if anchor is not None:
        p = Path(anchor).resolve()
        if p.is_file():
            p = p.parent
        # Files in `src/` -> parent is repo root; files in `src/bean_resources/` -> parent.parent
        if p.name == "bean_resources" and p.parent.name == "src":
            return p.parent.parent
        return p.parent
    return Path(__file__).resolve().parent.parent.parent


def find_runtime_dir(
    runtime_dir: Optional[Union[str, Path]] = None,
    *,
    anchor: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the Bean `runtime/` directory dynamically.

    Precedence:
      1. Explicit `runtime_dir` argument (if supplied),
      2. `BEAN_RUNTIME_DIR` environment variable (if set and non-empty),
      3. Installed package resources (`bean_resources/runtime`),
      4. Repository checkout (`<repo>/runtime`) relative to `anchor`,
      5. `<cwd>/runtime` and ancestor directories.
    """
    if runtime_dir is not None:
        return Path(runtime_dir).expanduser().resolve()

    env_dir = os.environ.get("BEAN_RUNTIME_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    pkg_dir = get_packaged_runtime_dir()
    if pkg_dir is not None:
        return pkg_dir

    repo_cand = _repo_root_from_anchor(anchor) / "runtime"
    if _is_valid_runtime_dir(repo_cand):
        return repo_cand.resolve()

    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        cand = base / "runtime"
        if _is_valid_runtime_dir(cand):
            return cand.resolve()

    return repo_cand


def find_runtime_file(
    filename: str,
    *,
    runtime_dir: Optional[Union[str, Path]] = None,
    anchor: Optional[Union[str, Path]] = None,
) -> Path:
    """Locate a named file inside Bean's resolved `runtime/` directory."""
    return find_runtime_dir(runtime_dir, anchor=anchor) / filename


def _iter_lean_source_files(src_root: Path) -> List[Path]:
    """Enumerate clean Lean project source files (excluding `.lake` caches & generated artifacts)."""
    files: List[Path] = []
    for root_file in _LEAN_ROOT_FILES:
        p = src_root / root_file
        if p.is_file():
            files.append(p)
    lakefile_lean = src_root / "lakefile.lean"
    if lakefile_lean.is_file():
        files.append(lakefile_lean)

    bean_dir = src_root / "Bean"
    if bean_dir.is_dir():
        for dirpath, dirnames, filenames in os.walk(bean_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in _LEAN_EXCLUDED_DIRS)
            for fn in sorted(filenames):
                if fn.endswith(".lean"):
                    files.append(Path(dirpath) / fn)
    return sorted(set(files))


def _lean_sources_fingerprint(src_root: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over all Lean project sources and config."""
    h = hashlib.sha256()
    for p in _iter_lean_source_files(src_root):
        rel = p.relative_to(src_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _default_lean_cache_base() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "bean" / "lean_workspaces"
    return Path.home() / ".cache" / "bean" / "lean_workspaces"


def _elan_env() -> Dict[str, str]:
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    if Path(elan_bin).is_dir() and elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def prepare_lean_workspace(
    dest: Optional[Union[str, Path]] = None,
    *,
    source_dir: Optional[Union[str, Path]] = None,
    build: bool = False,
    targets: Sequence[str] = ("Bean", "Bean.Verified"),
    overwrite: bool = False,
    timeout_s: float = 600.0,
) -> Path:
    """Materialize a clean, writable Lean 4 Lake workspace from packaged or source Lean files.

    Useful when running from an installed PyPI wheel (where `site-packages` may be
    read-only or shared) or when creating isolated verification workspaces.

    Args:
        dest: Destination directory. Defaults to a content-hashed directory under
            `~/.cache/bean/lean_workspaces/<fingerprint>`.
        source_dir: Source `lean/` directory. Defaults to packaged resources (when
            installed) or the repository `lean/` directory.
        build: If True, run `lake build <targets>` inside the materialized workspace.
        targets: Lake targets to build when `build=True`.
        overwrite: If True, overwrite existing files in `dest` even if unchanged.
        timeout_s: Subprocess timeout for `lake build`.
    """
    if source_dir is not None:
        src_root = Path(source_dir).expanduser().resolve()
    else:
        src_root = get_packaged_lean_dir()
        if src_root is None:
            cand = _repo_root_from_anchor(__file__) / "lean"
            if _is_valid_lean_dir(cand):
                src_root = cand.resolve()
            else:
                raise FileNotFoundError(
                    "Unable to locate Bean Lean 4 source files in installed package resources "
                    "or repository checkout. Pass `source_dir` explicitly or set BEAN_LEAN_DIR."
                )

    if not _is_valid_lean_dir(src_root):
        raise FileNotFoundError(
            f"Lean 4 source directory {str(src_root)!r} does not contain lakefile.toml or lakefile.lean."
        )

    if dest is None:
        fp = _lean_sources_fingerprint(src_root)
        target_root = (_default_lean_cache_base() / f"bean-lean-{fp}").resolve()
    else:
        target_root = Path(dest).expanduser().resolve()

    target_root.mkdir(parents=True, exist_ok=True)
    for src_file in _iter_lean_source_files(src_root):
        rel = src_file.relative_to(src_root)
        dst_file = target_root / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if overwrite or not dst_file.is_file() or dst_file.read_bytes() != src_file.read_bytes():
            shutil.copy2(src_file, dst_file)

    if build:
        env = _elan_env()
        lake_bin = shutil.which("lake", path=env.get("PATH"))
        if lake_bin is None:
            raise FileNotFoundError(
                "Lean 4 `lake` binary not found on PATH; install Lean 4 via elan before building the workspace."
            )
        cmd = [lake_bin, "build", *targets]
        proc = subprocess.run(
            cmd,
            cwd=str(target_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"`{' '.join(cmd)}` failed in {target_root} (exit {proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        try:
            from bean_lean_runner import clear_lean_env_cache
            clear_lean_env_cache()
        except Exception:
            pass

    return target_root


def list_packaged_resources() -> Dict[str, List[str]]:
    """Return sorted relative file lists for packaged `lean` and `runtime` resources."""
    result: Dict[str, List[str]] = {"lean": [], "runtime": []}
    lean_dir = get_packaged_lean_dir()
    if lean_dir is not None:
        result["lean"] = [
            p.relative_to(lean_dir).as_posix() for p in _iter_lean_source_files(lean_dir)
        ]
    rt_dir = get_packaged_runtime_dir()
    if rt_dir is not None:
        rt_files: List[str] = []
        for p in sorted(rt_dir.iterdir()):
            if p.is_file() and p.suffix in _RUNTIME_ALLOWED_SUFFIXES:
                rt_files.append(p.name)
        result["runtime"] = rt_files
    return result


__all__ = [
    "find_runtime_dir",
    "find_runtime_file",
    "get_packaged_lean_dir",
    "get_packaged_runtime_dir",
    "list_packaged_resources",
    "prepare_lean_workspace",
]
