# Cleanup lessons

## 2026-12-05

- A generated `scripts/__pycache__/kaibench_compare.cpython-315.pyc` was tracked. Python bytecode is interpreter-specific, can go stale, and needlessly adds binary churn. Removed the cache, preserving `scripts/kaibench_compare.py`, and ignored `__pycache__/` and `*.py[cod]` so local verification cannot accidentally stage regenerated caches. Watch for generated files when using broad staging commands after Python checks.
