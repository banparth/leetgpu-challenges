#!/usr/bin/env python3
"""
Local LeetGPU challenge runner.

Loads challenge.py, generates the same test cases the website uses, runs the user's
`solve` against `reference_impl`, reports pass/fail and timing on whatever GPU is
attached. Avoids the website submission budget so you can iterate freely.

Supported languages: cuda, pytorch, triton.

Layout expected:
    challenges/<difficulty>/<n>_<name>/
        challenge.py
        solution/
            solution.cu          (--language cuda)
            solution.pytorch.py  (--language pytorch)
            solution.triton.py   (--language triton)
            # solution.py is also accepted for python langs (single-file workflow)

Usage:
    .venv/bin/python scripts/run_local.py challenges/easy/1_vector_add --language cuda
    .venv/bin/python scripts/run_local.py challenges/easy/1_vector_add --language pytorch
    .venv/bin/python scripts/run_local.py challenges/easy/1_vector_add --language triton --no-perf

Note: timing is measured on the local GPU (likely not a Tesla T4), so absolute
numbers will not match the LeetGPU leaderboard. Use it for correctness and for
relative speedups while iterating; reserve `scripts/run_challenge.py` for final
T4 numbers.
"""

import argparse
import ctypes
import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import torch

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("leetgpu-local")

LANG_EXT = {"cuda": "cu", "pytorch": "py", "triton": "py"}


# ---------------------------------------------------------------------------
# Loading the challenge.py
# ---------------------------------------------------------------------------


def load_challenge(challenge_dir: Path):
    """Import the challenge's challenge.py and instantiate Challenge()."""
    challenge_py = challenge_dir / "challenge.py"
    if not challenge_py.exists():
        raise FileNotFoundError(f"missing {challenge_py}")

    # challenge.py imports `from core.challenge_base import ChallengeBase`, so we
    # need the `challenges/` root on sys.path.
    challenges_root = challenge_dir.parent.parent
    sys.path.insert(0, str(challenges_root))
    try:
        spec = importlib.util.spec_from_file_location("challenge_module", challenge_py)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Challenge()
    finally:
        sys.path.remove(str(challenges_root))
        sys.modules.pop("challenge_module", None)


def find_solution(challenge_dir: Path, language: str) -> Path:
    """Locate the solution file for `language`.

    Preference order so pytorch / triton / cute can coexist as
    `solution.<lang>.py` (mirrors how starter files are named):
        1. solution/solution.<language>.<ext>   e.g. solution.triton.py
        2. solution/solution.<ext>              fallback single-file layout
    """
    sol_dir = challenge_dir / "solution"
    ext = LANG_EXT[language]
    qualified = sol_dir / f"solution.{language}.{ext}"
    if qualified.exists():
        return qualified
    plain = sol_dir / f"solution.{ext}"
    if plain.exists():
        return plain
    raise FileNotFoundError(
        f"no solution file at {qualified} or {plain}. "
        f"Create solution/solution.{language}.{ext} (or solution.{ext})."
    )


# ---------------------------------------------------------------------------
# CUDA: compile + ctypes
# ---------------------------------------------------------------------------


def build_cuda(src: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "nvcc",
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-arch=native",
        str(src),
        "-o",
        str(out),
    ]
    log.info("[nvcc] %s", " ".join(cmd))
    subprocess.check_call(cmd)


def load_cuda(lib_path: Path, signature: Dict[str, Tuple[Any, str]]):
    lib = ctypes.CDLL(str(lib_path))
    lib.solve.argtypes = [ctype for ctype, _ in signature.values()]
    lib.solve.restype = None
    return lib


def make_cuda_call(lib, signature: Dict[str, Tuple[Any, str]]) -> Callable[[Dict], None]:
    def call(test_case: Dict[str, Any]) -> None:
        args = []
        for name, (ctype, _) in signature.items():
            v = test_case[name]
            if torch.is_tensor(v):
                args.append(ctypes.cast(v.data_ptr(), ctype))
            else:
                args.append(v)
        lib.solve(*args)
        torch.cuda.synchronize()

    return call


# ---------------------------------------------------------------------------
# Python (pytorch / triton): import + call
# ---------------------------------------------------------------------------


def load_python_solve(solution_path: Path) -> Callable:
    """Import solution.py and return its `solve` function."""
    spec = importlib.util.spec_from_file_location("user_solution", solution_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "solve"):
        raise AttributeError(f"{solution_path} does not define a `solve` function")
    return module.solve


def make_python_call(
    solve_fn: Callable, signature: Dict[str, Tuple[Any, str]]
) -> Callable[[Dict], None]:
    def call(test_case: Dict[str, Any]) -> None:
        kwargs = {name: test_case[name] for name in signature}
        solve_fn(**kwargs)
        torch.cuda.synchronize()

    return call


# ---------------------------------------------------------------------------
# Test case utilities
# ---------------------------------------------------------------------------


def clone_case(tc: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in tc.items()}


def compare_outputs(
    user_tc: Dict, ref_tc: Dict, signature: Dict, atol: float, rtol: float
) -> List[Tuple[str, str]]:
    """Return list of (param_name, reason) for each output that doesn't match."""
    failures: List[Tuple[str, str]] = []
    for name, (_, direction) in signature.items():
        if direction not in ("out", "inout"):
            continue
        u, r = user_tc[name], ref_tc[name]
        if not torch.is_tensor(u) or not torch.is_tensor(r):
            continue
        if u.shape != r.shape:
            failures.append((name, f"shape mismatch: {tuple(u.shape)} vs {tuple(r.shape)}"))
            continue
        if u.dtype != r.dtype:
            failures.append((name, f"dtype mismatch: {u.dtype} vs {r.dtype}"))
            continue
        if not torch.allclose(u, r, atol=atol, rtol=rtol, equal_nan=False):
            diff = (u.float() - r.float()).abs()
            failures.append(
                (
                    name,
                    f"max_abs_diff={diff.max().item():.3e}, "
                    f"mean_abs_diff={diff.mean().item():.3e}",
                )
            )
    return failures


def run_one_case(challenge, call: Callable, tc: Dict, signature: Dict) -> List[Tuple[str, str]]:
    """Run a single test case and return failures (empty on success)."""
    ref = clone_case(tc)
    user = clone_case(tc)
    challenge.reference_impl(**{n: ref[n] for n in signature})
    call(user)
    return compare_outputs(user, ref, signature, challenge.atol, challenge.rtol)


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------


def case_summary(tc: Dict, signature: Dict) -> str:
    """Short human-readable description of a test case for log lines."""
    parts = []
    for name, (_, direction) in signature.items():
        v = tc[name]
        if torch.is_tensor(v):
            if direction == "in":
                parts.append(f"{name}={tuple(v.shape)}")
        elif isinstance(v, int):
            parts.append(f"{name}={v}")
    return ", ".join(parts) if parts else "<no inputs>"


def run_example(challenge, call: Callable) -> bool:
    sig = challenge.get_solve_signature()
    tc = challenge.generate_example_test()
    print("\n=== example test ===")
    failures = run_one_case(challenge, call, tc, sig)
    if failures:
        for n, d in failures:
            print(f"  FAIL  {n}: {d}")
        return False
    print(f"  PASS  ({case_summary(tc, sig)})")
    return True


def run_functional(challenge, call: Callable) -> bool:
    sig = challenge.get_solve_signature()
    cases = challenge.generate_functional_test()
    print(f"\n=== functional tests ({len(cases)} cases) ===")
    passed = 0
    for i, tc in enumerate(cases):
        try:
            failures = run_one_case(challenge, call, tc, sig)
        except Exception as e:  # noqa: BLE001 - user code can raise anything
            print(f"  [{i:2d}] FAIL  solve raised {type(e).__name__}: {e}")
            continue
        if failures:
            detail = "; ".join(f"{n}: {d}" for n, d in failures)
            print(f"  [{i:2d}] FAIL  {case_summary(tc, sig)} -> {detail}")
        else:
            print(f"  [{i:2d}] PASS  {case_summary(tc, sig)}")
            passed += 1
    print(f"--- {passed}/{len(cases)} passed ---")
    return passed == len(cases)


def run_performance(challenge, call: Callable, warmup: int, iters: int) -> bool:
    sig = challenge.get_solve_signature()
    perf_tc = challenge.generate_performance_test()
    print(f"\n=== performance test ({case_summary(perf_tc, sig)}) ===")

    # Correctness on the perf case before timing — saves you from celebrating a fast wrong answer.
    failures = run_one_case(challenge, call, perf_tc, sig)
    if failures:
        for n, d in failures:
            print(f"  CORRECTNESS FAIL  {n}: {d}")
        return False
    print("  correctness: PASS")

    for _ in range(warmup):
        call(perf_tc)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms: List[float] = []
    for _ in range(iters):
        start.record()
        call(perf_tc)
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    times_ms.sort()
    best = times_ms[0]
    median = times_ms[len(times_ms) // 2]
    mean = sum(times_ms) / len(times_ms)
    p95 = times_ms[min(len(times_ms) - 1, int(round(0.95 * (len(times_ms) - 1))))]
    stddev = (sum((t - mean) ** 2 for t in times_ms) / len(times_ms)) ** 0.5

    def fmt(ms_value: float) -> str:
        # Show ms to 4 decimals (= 0.0001 ms = 100 ns) and µs to 2 decimals.
        # CUDA event resolution is ~0.5 µs, so this exposes all real precision.
        return f"{ms_value:10.4f} ms  ({ms_value * 1000.0:10.2f} \u00b5s)"

    print(f"  iters={iters} warmup={warmup} on {torch.cuda.get_device_name(0)}")
    print(f"    best   : {fmt(best)}")
    print(f"    median : {fmt(median)}")
    print(f"    mean   : {fmt(mean)}")
    print(f"    p95    : {fmt(p95)}")
    print(f"    stddev : {fmt(stddev)}")
    return True


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a LeetGPU challenge locally (no website submission)."
    )
    parser.add_argument("challenge_path", type=Path, help="Path to challenge directory")
    parser.add_argument(
        "--language",
        choices=sorted(LANG_EXT),
        default="cuda",
        help="Solution language (default: cuda)",
    )
    parser.add_argument("--no-example", action="store_true", help="Skip example test")
    parser.add_argument("--no-functional", action="store_true", help="Skip functional tests")
    parser.add_argument("--no-perf", action="store_true", help="Skip performance timing")
    parser.add_argument("--warmup", type=int, default=3, help="Perf warmup iters (default: 3)")
    parser.add_argument("--iters", type=int, default=10, help="Perf timed iters (default: 10)")
    parser.add_argument(
        "--force-rebuild", action="store_true", help="Rebuild CUDA solution even if .so is fresh"
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        log.error("CUDA not available on this machine")
        return 1

    challenge_dir = args.challenge_path.resolve()
    if not challenge_dir.is_dir():
        log.error("%s is not a directory", challenge_dir)
        return 1

    challenge = load_challenge(challenge_dir)
    sig = challenge.get_solve_signature()

    print(f"Challenge: {challenge.name}")
    print(f"Language : {args.language}")
    print(f"Device   : {torch.cuda.get_device_name(0)}")
    print(f"Tolerance: atol={challenge.atol}, rtol={challenge.rtol}")

    sol_path = find_solution(challenge_dir, args.language)
    print(f"Solution : {sol_path.relative_to(challenge_dir.parent.parent.parent)}")

    if args.language == "cuda":
        lib_path = challenge_dir / "solution" / "build" / "solution.so"
        needs_build = (
            args.force_rebuild
            or not lib_path.exists()
            or sol_path.stat().st_mtime > lib_path.stat().st_mtime
        )
        if needs_build:
            build_cuda(sol_path, lib_path)
        else:
            print(f"[nvcc] up-to-date: {lib_path.name}")
        lib = load_cuda(lib_path, sig)
        call = make_cuda_call(lib, sig)
    else:
        solve_fn = load_python_solve(sol_path)
        call = make_python_call(solve_fn, sig)

    all_ok = True
    if not args.no_example:
        all_ok &= run_example(challenge, call)
    if not args.no_functional:
        all_ok &= run_functional(challenge, call)
    if not args.no_perf:
        all_ok &= run_performance(challenge, call, args.warmup, args.iters)

    print()
    print("RESULT: PASS" if all_ok else "RESULT: FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
