"""Tiny PASS/FAIL registry used by the validation tests in the notebooks.

`check()` prints and records a result. Inside `collect()` (used by the mutation
tests) results go into a separate list and nothing is printed, so the whole test
suite can be re-run silently against a deliberately broken implementation.
"""

from contextlib import contextmanager

CHECKS: list[tuple[str, bool, str]] = []
_sink: list | None = None


def check(name: str, passed: bool, detail: str = "") -> bool:
    """Print and record one validation check."""
    passed = bool(passed)
    if _sink is not None:
        _sink.append((name, passed, detail))
        return passed
    CHECKS.append((name, passed, detail))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return passed


@contextmanager
def collect():
    """Collect checks silently: `with collect() as results: run_tests()`."""
    global _sink
    previous, _sink = _sink, []
    try:
        yield _sink
    finally:
        _sink = previous


def summary() -> None:
    n_pass = sum(p for _, p, _ in CHECKS)
    print(f"{n_pass}/{len(CHECKS)} checks passed\n")
    for name, passed, detail in CHECKS:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
