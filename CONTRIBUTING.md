# Contributing to HKND

HKND is built under one rule: **NOTHING IS OPTIONAL.** Every
capability must function computationally one way or another, with a
built-in path that always works. External accelerators (BLAS, GPU)
may be auto-detected and used when faster, but never required.

Before opening a PR:
- `./build.sh` passes (tests + C ABI + ctypes demos)
- `./build.sh fuzz` passes against NumPy
- New features come with tests; new numerics come with a fuzz op or a
  reference-value check
- No new required dependencies. Header-only C++17 stays the default.

Bug reports with a minimal repro (shape, operation, expected vs
actual) are gold.
