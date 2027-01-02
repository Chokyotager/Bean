"""Fast, thread-safe Lean 4 kernel runner and bounded parallel execution helpers.

Resolves `lean` binary and `LEAN_PATH` once per `lean_dir` via `lake env` (caching
in-process under a lock), then invokes `lean` directly — running the exact same
Lean 4 kernel (`by decide`, `#print axioms`, zero `native_decide`) without paying
repeated `lake` manifest-resolution startup overhead or lock contention under
multi-core parallel certificate checks.

Lean workspace resolution is strictly dynamic (never frozen at import time):
  1. Explicit `lean_dir` argument,
  2. `BEAN_LEAN_DIR` environment variable,
  3. Installed package resources (`bean_resources/lean`),
  4. Source checkout (`<repo>/lean` relative to `anchor`, then `<cwd>/lean` ancestors).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar, Union

T = TypeVar("T")
R = TypeVar("R")

_ENV_LOCK = threading.Lock()
_LEAN_ENV_CACHE: Dict[str, Tuple[Optional[str], Dict[str, str]]] = {}


def _base_env() -> Dict[str, str]:
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    if Path(elan_bin).is_dir() and elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def _is_lake_workspace(path: Path) -> bool:
    return path.is_dir() and (
        (path / "lakefile.toml").is_file() or (path / "lakefile.lean").is_file()
    )


def resolve_lean_dir(
    lean_dir: Optional[Union[str, Path]] = None,
    *,
    anchor: Optional[Union[str, Path]] = None,
) -> Path:
    """Dynamically resolve the Bean `lean/` Lake workspace.

    Precedence:
      1. Explicit `lean_dir` argument (when not `None`),
      2. `BEAN_LEAN_DIR` environment variable (when set and non-empty),
      3. Installed package resources (`bean_resources.get_packaged_lean_dir()`),
      4. Source checkout `<repo>/lean` relative to `anchor` (if valid),
      5. `<cwd>/lean` and ancestor directories containing `lean/lakefile.{toml,lean}`.

    Never caches the resolved path across calls so runtime changes to `BEAN_LEAN_DIR`
    or per-call `lean_dir` arguments take effect immediately.
    """
    if lean_dir is not None:
        return Path(lean_dir).expanduser().resolve()

    env_dir = os.environ.get("BEAN_LEAN_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    try:
        from bean_resources import get_packaged_lean_dir

        pkg_lean = get_packaged_lean_dir()
        if pkg_lean is not None:
            return pkg_lean
    except Exception:
        pass

    fallback: Optional[Path] = None
    if anchor is not None:
        cand = Path(anchor).resolve().parent.parent / "lean"
        fallback = cand
        if _is_lake_workspace(cand) or cand.is_dir():
            return cand

    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        cand = base / "lean"
        if _is_lake_workspace(cand):
            return cand

    return fallback if fallback is not None else (cwd / "lean")


def find_lean_dir(
    anchor: Optional[Union[str, Path]] = None,
    *,
    lean_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Backward-compatible wrapper around `resolve_lean_dir(lean_dir, anchor=anchor)`."""
    return resolve_lean_dir(lean_dir, anchor=anchor)


def get_lean_invocation(lean_dir: Union[str, Path]) -> Tuple[Optional[str], Dict[str, str]]:
    """Return `(lean_bin, env_with_LEAN_PATH)` cached per `lean_dir`.

    If `lake` or `lean` cannot be resolved directly, returns `(None, base_env)` so
    callers seamlessly fall back to `["lake", "env", "lean", ...]`.
    """
    key = str(Path(lean_dir).expanduser().resolve())
    with _ENV_LOCK:
        cached = _LEAN_ENV_CACHE.get(key)
        if cached is not None:
            return cached

    env = _base_env()
    lean_bin: Optional[str] = None
    try:
        pr = subprocess.run(
            ["lake", "env", "sh", "-c", 'printf "%s\\n%s\\n" "$(command -v lean)" "$LEAN_PATH"'],
            cwd=key,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if pr.returncode == 0:
            lines = pr.stdout.splitlines()
            if len(lines) >= 2 and lines[0].strip() and lines[1].strip():
                cand_bin = lines[0].strip()
                cand_path = lines[1].strip()
                if Path(cand_bin).is_file():
                    lean_bin = cand_bin
                    env["LEAN_PATH"] = cand_path
    except Exception:
        lean_bin = None

    with _ENV_LOCK:
        _LEAN_ENV_CACHE[key] = (lean_bin, env)
    return lean_bin, env


def clear_lean_env_cache() -> None:
    """Clear the cached `(lean_bin, LEAN_PATH)` mapping (e.g. after rebuilding `.olean`s)."""
    with _ENV_LOCK:
        _LEAN_ENV_CACHE.clear()


def _has_built_oleans(path: Path) -> bool:
    return (path / ".lake" / "build" / "lib" / "lean" / "Bean" / "Verified.olean").is_file()


def _packaged_lean_source_hash(src_dir: Path) -> str:
    h = hashlib.sha256()
    for rel in sorted(p.relative_to(src_dir) for p in src_dir.rglob("*") if p.is_file() and ".lake" not in p.parts):
        h.update(str(rel).encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256((src_dir / rel).read_bytes()).hexdigest().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _ensure_built_packaged_workspace(src_dir: Path) -> Path:
    """When `src_dir` is a packaged `bean_resources/lean` source tree without prebuilt
    `.olean` files, materialize and build it once into a content-addressed writable user
    cache directory (guarded by `fcntl.flock`) without mutating `site-packages`."""
    if _has_built_oleans(src_dir):
        return src_dir
    if os.environ.get("BEAN_AUTO_BUILD_LEAN", "1").strip() == "0":
        return src_dir
    # Only auto-materialize packaged `bean_resources/lean` trees (never hijack explicit user dirs)
    try:
        from bean_resources import get_packaged_lean_dir
        pkg_lean = get_packaged_lean_dir()
        if pkg_lean is None or pkg_lean.resolve() != src_dir.resolve():
            return src_dir
    except Exception:
        return src_dir

    env = _base_env()
    lake_bin = shutil.which("lake", path=env.get("PATH"))
    if lake_bin is None:
        return src_dir

    cache_root = Path(
        os.environ.get("BEAN_LEAN_CACHE_DIR")
        or (Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "bean")
    ).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    ws_hash = _packaged_lean_source_hash(src_dir)
    ws_dir = cache_root / f"lean_ws_{ws_hash}"
    marker = ws_dir / ".bean_built_ok"
    if marker.is_file() and _has_built_oleans(ws_dir):
        return ws_dir

    lock_path = cache_root / f".lean_ws_{ws_hash}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if marker.is_file() and _has_built_oleans(ws_dir):
                return ws_dir
            if ws_dir.exists():
                shutil.rmtree(ws_dir)
            shutil.copytree(src_dir, ws_dir, ignore=shutil.ignore_patterns(".lake", "__pycache__"))
            pr = subprocess.run(
                [lake_bin, "build", "Bean", "Bean.Verified"],
                cwd=str(ws_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if pr.returncode == 0 and _has_built_oleans(ws_dir):
                marker.write_text(ws_hash + "\n", encoding="utf-8")
                return ws_dir
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return src_dir


def run_lean(
    args: Sequence[str],
    lean_dir: Optional[Union[str, Path]] = None,
    *,
    input_text: Optional[str] = None,
    timeout_s: Optional[float] = 90.0,
) -> subprocess.CompletedProcess:
    """Execute Lean 4 directly using cached `LEAN_PATH`, falling back to `lake env lean`."""
    resolved_dir = resolve_lean_dir(lean_dir, anchor=__file__)
    if not _is_lake_workspace(resolved_dir):
        msg = (
            f"Bean Lean 4 workspace not found at {str(resolved_dir)!r}. "
            "Strict Lean verification requires the Bean `lean/` Lake project: "
            "pass `lean_dir=...` or set BEAN_LEAN_DIR=/path/to/Bean/lean "
            "(and ensure Lean 4 / `lake` is installed)."
        )
        return subprocess.CompletedProcess(args=["lake", "env", "lean", *args], returncode=127, stdout="", stderr=msg)

    # If `resolved_dir` is the read-only packaged `bean_resources/lean` tree (whether resolved
    # implicitly or forwarded after `resolve_lean_dir()`), materialize/build it once in user cache.
    resolved_dir = _ensure_built_packaged_workspace(resolved_dir)

    lean_bin, env = get_lean_invocation(resolved_dir)
    if lean_bin is not None:
        cmd = [lean_bin, *args]
    else:
        lake_bin = shutil.which("lake", path=env.get("PATH"))
        if lake_bin is None:
            msg = (
                f"Lean 4 `lake` binary not found on PATH (workspace: {str(resolved_dir)!r}). "
                "Install Lean 4 via elan and ensure `lake` is on PATH, or set BEAN_LEAN_DIR "
                "to a built Bean `lean/` workspace."
            )
            return subprocess.CompletedProcess(args=["lake", "env", "lean", *args], returncode=127, stdout="", stderr=msg)
        cmd = [lake_bin, "env", "lean", *args]
    return subprocess.run(
        cmd,
        cwd=str(resolved_dir),
        env=env,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def default_parallel_workers(cap: int = 12) -> int:
    """Choose a safe default worker count for parallel Lean / nvcc subprocesses."""
    raw = os.environ.get("BEAN_TEST_WORKERS")
    if raw:
        try:
            v = int(raw)
            if v >= 1:
                return v
        except ValueError:
            pass
    cpus = os.cpu_count() or 4
    return max(2, min(cap, max(2, cpus // 2)))


def map_parallel(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: Optional[int] = None,
) -> List[R]:
    """Run `fn` across `items` using a bounded `ThreadPoolExecutor`, preserving input order.

    Intended for subprocess-bound work (`lean`, `nvcc`, `g++`) where Python releases the GIL
    and true multi-core parallelism is achieved without pickling overhead.
    """
    item_list = list(items)
    if len(item_list) <= 1:
        return [fn(x) for x in item_list]
    workers = min(len(item_list), max_workers if max_workers is not None else default_parallel_workers())
    if workers <= 1:
        return [fn(x) for x in item_list]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, item_list))
