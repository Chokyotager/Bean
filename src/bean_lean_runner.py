"""Fast, thread-safe Lean 4 kernel runner and bounded parallel execution helpers.

Resolves `lean` binary and `LEAN_PATH` once per `lean_dir` via `lake env` (caching
in-process under a lock), then invokes `lean` directly — running the exact same
Lean 4 kernel (`by decide`, `#print axioms`, zero `native_decide`) without paying
repeated `lake` manifest-resolution startup overhead or lock contention under
multi-core parallel certificate checks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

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


def find_lean_dir(anchor: Optional[str] = None) -> Path:
    """Locate the Bean `lean/` Lake workspace whether running from source or an installed wheel.

    Search order:
      1. `BEAN_LEAN_DIR` environment variable (if set and existing),
      2. `<repo>/lean` relative to `anchor` (source checkout),
      3. `<cwd>/lean` and ancestor directories containing `lean/lakefile.{lean,toml}`.
    """
    env_dir = os.environ.get("BEAN_LEAN_DIR")
    if env_dir:
        p_env = Path(env_dir).expanduser().resolve()
        if p_env.is_dir():
            return p_env

    fallback: Optional[Path] = None
    if anchor is not None:
        cand = Path(anchor).resolve().parent.parent / "lean"
        fallback = cand
        if (cand / "lakefile.lean").is_file() or (cand / "lakefile.toml").is_file() or cand.is_dir():
            return cand

    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        cand = base / "lean"
        if (cand / "lakefile.lean").is_file() or (cand / "lakefile.toml").is_file():
            return cand

    return fallback if fallback is not None else (cwd / "lean")


def get_lean_invocation(lean_dir: Path) -> Tuple[Optional[str], Dict[str, str]]:
    """Return `(lean_bin, env_with_LEAN_PATH)` cached per `lean_dir`.

    If `lake` or `lean` cannot be resolved directly, returns `(None, base_env)` so
    callers seamlessly fall back to `["lake", "env", "lean", ...]`.
    """
    key = str(Path(lean_dir).resolve())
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


def run_lean(
    args: Sequence[str],
    lean_dir: Path,
    *,
    input_text: Optional[str] = None,
    timeout_s: Optional[float] = 90.0,
) -> subprocess.CompletedProcess:
    """Execute Lean 4 directly using cached `LEAN_PATH`, falling back to `lake env lean`."""
    resolved_dir = Path(lean_dir).expanduser().resolve()
    if not resolved_dir.is_dir() or not (
        (resolved_dir / "lakefile.toml").is_file() or (resolved_dir / "lakefile.lean").is_file()
    ):
        msg = (
            f"Bean Lean 4 workspace not found at {str(resolved_dir)!r}. "
            "Strict Lean verification requires the Bean `lean/` Lake project: "
            "set BEAN_LEAN_DIR=/path/to/Bean/lean (and ensure Lean 4 / `lake` is installed)."
        )
        return subprocess.CompletedProcess(args=["lake", "env", "lean", *args], returncode=127, stdout="", stderr=msg)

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
