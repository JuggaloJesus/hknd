# HKND status ledger

## 2026-12-23 — v0.1.0 built and delivered

Origin: Travis asked "Does C++ need its own version of NumPy?" then
directed "Build it." No existing ndarray build was in the workspace;
Eigen/xtensor/Armadillo are not installed here. Built our own, per his
C++-first / build-from-scratch standing direction.

Scope delivered (v0.1 core): header-only C++17 `ndarray<T>` with
shared-storage views, NumPy broadcasting, ufuncs, reductions (scalar +
axis), factories, shape ops, sort/cumsum/diff/unique, matmul/dot/linalg
solve-inv-det-norm, `.npy` read/write, savetxt/loadtxt, allocation cache.
Explicitly NOT in v0.1: FFT, eig/SVD/QR/lstsq, batched matmul, fancy or
boolean-mask indexing, complex/string dtypes, GPU, threading. Each is a
separate choice for a later version (see README roadmap).

Verification (this VM, g++ 13.3):
- 103/103 tests pass (`tests/test_hknd.cpp`), including view-aliasing,
  broadcasting errors, Fortran-order .npy crafted by hand.
- ASan + UBSan clean (allocation-cache leak at exit found and fixed with
  a cache destructor).
- .npy interop both directions against NumPy 1.26.4: HKND files load in
  NumPy; NumPy C/Fortran/float32/int32 files load in HKND.
- Benchmarks in README. Caveat recorded there: this NumPy links
  reference BLAS, so the matmul comparison flatters HKND; elementwise and
  reduction parity-or-better is the fair claim.
- Perf fixes found by benchmarking, in order: uninitialized outputs,
  8-accumulator sum, last-axis broadcast fast path, allocation cache
  (16M-double add: 197 ms → 16 ms).

Gates / open:
- MSVC/Victus compile unproven — next hardware gate is Travis building
  the demo on the Victus (or Muse cross-checking if a route exists).
- License undecided (README says so; Travis's call).
- v0.2 scope is Travis's pick from the roadmap list; nothing started.

## 2026-12-23 — v0.2.0: FFT + fancy indexing + threading + BLAS + C ABI

Travis picked FFT + fancy indexing, then expanded same night: "Also make
sure to include that threading and optional BLAS... build a true library
here in C++ that makes NumPy look like childs play." Then, on seeing
"optional": "NOTHING IS OPTIONAL. Everything needs to be able to
function computationally ONE WAY OR ANOTHER." Then: "EVERYTHING" /
"HELP IT LINK TOGETHER."

Standing principle recorded: NOTHING IS OPTIONAL. Every capability has
a built-in path that always functions; external accelerators (BLAS)
are auto-detected at runtime and used only if calibration shows them
faster; threading falls back to serial; FFT works at every length.
HKND is the shared computational core meant to link his projects
(Genesis, labs, UMBRASONIC, ForgeCAD, games) through one library with
C++ / C ABI / .npy doors.

Delivered in v0.2.0:
- complex<double> arrays (arithmetic, abs/real/imag/conj, printing,
  .npy <c16 interop verified).
- FFT: radix-2 (roots table) + Bluestein any-length, fft/ifft/rfft/
  irfft/fft2/ifft2/shifts/freqs, axis/n/norm. Vs NumPy refs: max err
  1.8e-13 (n=100), 8.1e-13 (n=97 prime), fft2 1.1e-14.
- Fancy indexing: a[idx], a[mask] both forms, take(axis), multi-axis
  fancy with broadcasting index arrays, put, add_at, argwhere,
  where_indices, roll. Fast paths: slice memcpy gather, parallel
  mask select (151 ms -> 10 ms gather, 99 -> 10 ms mask vs first cut).
- Threading: std::thread parallel_for with spawn-failure serial
  fallback, set_num_threads, thresholds so small ops stay serial.
  Wired into elementwise, sum, count_nonzero, matmul, gather, mask,
  FFT lines. Threaded results verified identical to serial in tests.
- BLAS: runtime dlopen auto-detect (OpenBLAS/reference/MKL, Windows
  LoadLibrary path written unproven), one-time calibration vs built-in
  packed-panel kernel, fastest wins. On this VM reference BLAS loses
  (~106 ms vs 20 ms at 512) so built-in runs; blas_auto_selected()
  reports the decision. No compile flag, no linking required.
- Built-in matmul upgraded: B packed into 64-row panels (~1.6x serial
  at 1024: 8.8 -> 14.1 GFLOPS single-thread standalone measure).
- C ABI: hknd_c.h + src/hknd_c.cpp -> libhknd.so; C demo and Python
  ctypes demo (no NumPy) both pass in build.sh.

Verification: 174/174 tests; ASan+UBSan clean; TSan clean (needs
setarch -R in this VM); clean-zip rebuild checked before delivery.
Bench table + honest gaps (FFT, gather) in README.

Gates / open:
- Victus/MSVC compile + Windows BLAS detect unproven.
- License undecided.
- Next build list (not optional extras): eig/SVD/QR/Cholesky/lstsq,
  batched matmul, statistics, polynomials, more distributions,
  windows, GPU. Travis picks order.

## 2026-12-23 — v0.3.0: BUILD IT ALL

Travis: "BUILD IT ALL AND LET ME SEE MUH GRANDBABIES." Delivered the
remaining numerical surface in one version:
- Manipulation: tile/repeat/pad(4 modes)/split/array_split/atleast_*/
  broadcast_to/swapaxes/moveaxis/rot90/fliplr/flipud/logspace/geomspace,
  argsort(axis), argpartition, array1d.
- Statistics/signal: median/percentile/quantile/ptp/histogram/bincount/
  cov/corrcoef/average/gradient/interp/trapz/convolve/correlate,
  windows hanning/hamming/blackman/bartlett/kaiser, searchsorted/
  digitize, nansum/nanmean/nanmin/nanmax.
- Linalg complete: cholesky, qr (Householder), svd (one-sided Jacobi),
  eigh (cyclic Jacobi), eig (Hessenberg + Wilkinson-shift complex QR,
  complex values+vectors), lstsq, pinv, matrix_rank, cond, slogdet.
  SVD s0/cond and lstsq verified against NumPy references.
- Batched matmul with broadcasting batch dims (matmul routes >2-d).
- Polynomials: polyval/add/sub/mul/div/der/int/fit/roots/vander.
- Generator: 16 distributions + choice/shuffle/permutation +
  multivariate_normal (Cholesky).
- kron, tensordot, tril/triu, generic einsum (explicit output),
  fft::hfft/ihfft.

Verification: 218/218 tests (44 new), ASan+UBSan clean, C ABI + ctypes
demos still pass, clean-zip rebuild checked before delivery.
Remaining build list: GPU, datetime, string/object/masked/structured
dtypes. Gates unchanged: Victus/MSVC, Windows BLAS detect, license.

## 2026-12-23 — v0.4.0: hardening (fuzz + perf)

Travis picked hardening over new features after asking what still
needed improvement; also asked whether HKND needs GitHub — answered
no; options given (private / private repo for Windows CI / publish),
his pick pending. Nothing pushed anywhere.

- Differential fuzz harness: tests/fuzz_hknd.cpp generates random
  cases (24 op families), tests/fuzz_compare.py checks every output
  against NumPy. 7,300 cases across 5 seeds, zero failures.
  `./build.sh fuzz [cases] [seed]`.
- Thread pool replaces spawn-per-operation: persistent workers,
  spawn-failure serial fallback preserved, nested parallel_for from a
  worker runs serially (no deadlock). TSan clean.
- Packed rfft (even lengths): half-size complex FFT, 65.9 -> 40.7 ms
  at 2^20 in bench. Odd lengths keep the full-transform path.
- Gather prefetch: 10.1 -> 6.1 ms, now beats NumPy's 7.1 ms here.
- einsum fast paths (matmul/dot/transpose/trace/matvec/outer),
  repeat via take, constant pad via concatenate.
- Eig eigenvectors refined by inverse iteration; SVD U orthonormally
  completed for zero singular values.
- Bench this run: add 8.1 vs 17.4, sum 2.8 vs 8.0, mask 7.9 vs 38.1,
  matmul 1024 178 vs 706 (reference-BLAS caveat), FFT 65.9 vs 48.5
  and rFFT 40.7 vs 23.7 still NumPy's. Machine variance is large;
  ratios within a run are the signal.

Gates unchanged: Victus/MSVC + Windows BLAS detect unproven (private
GitHub repo + Actions would close this), license undecided, GitHub
decision pending his pick.
