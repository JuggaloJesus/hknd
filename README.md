# HKND — Hyper Kasual NDArray

**C++'s own NumPy-style array library.** Header-only C++17, zero
dependencies, plus a C ABI so C, Python, Rust, Go — anything that speaks
C — links the same computational core.

```cpp
#include <hknd/hknd.hpp>
using namespace hknd;

auto a = arange<double>(0, 12).reshape({3, 4});
auto b = a * 2.0 + 1.0;                     // elementwise, broadcasting
auto rows = a[ndarray<int64_t>({2, 0})];    // fancy indexing
auto big = a[a > 5.0];                      // boolean mask indexing
auto d = matmul(a, a.T());                  // built-in kernel or BLAS, fastest wins
auto F = fft::rfft(signal);                 // any length: radix-2 + Bluestein
save_npy("b.npy", b);                       // real .npy — np.load() reads it
```

Version **0.4.0** (2026-12-23) — hardening: fuzz-proven, thread pool, packed rfft.

## The rule: NOTHING IS OPTIONAL

Travis's directive, 2026-12-23: *"Everything needs to be able to
function computationally ONE WAY OR ANOTHER."* So:

- **No capability depends on an external library.** Matmul always works
  via the built-in packed-panel kernel. If a system BLAS (OpenBLAS, MKL,
  reference BLAS) exists at runtime, HKND auto-detects it with `dlopen`
  — no compile flag, no linking, no setup — calibrates it against the
  built-in kernel once, and uses whichever is actually faster on that
  machine. (On the build VM, reference BLAS loses calibration ~4×, so
  the built-in kernel runs. On a machine with OpenBLAS, BLAS would win
  and be used automatically.)
- **Threading always functions.** Large operations split across
  `std::thread`s; if threads cannot spawn, the same work runs serially.
  Small operations never spawn threads (per-operation thresholds), so
  per-frame sim/game calls pay nothing. `set_num_threads(1)` forces
  serial; default is hardware concurrency.
- **FFT works at every length.** Power-of-two lengths use radix-2
  Cooley–Tukey; every other length (including primes) uses Bluestein's
  chirp-z algorithm. No "size not supported."
- **Everything links together.** The C++ header, the C ABI
  (`hknd_c.h` + `libhknd`), and `.npy` files are three doors into the
  same core: C++ projects include it, C/Python/Rust link it, NumPy
  exchanges data with it.

## What it has

- `ndarray<T>` — dynamic-rank, strided, shared-storage views like NumPy
  (slice/transpose/reshape alias; `copy()` doesn't). Real and
  `complex<double>` dtypes.
- Broadcasting arithmetic, comparisons → `Mask`, `where()`, math ufuncs
  (real + complex), reductions (scalar + axis), factories
  (`arange linspace eye meshgrid`, seeded random), shape ops,
  sort/cumsum/diff/unique.
- **Fancy indexing**: `a[index_array]`, `a[mask]` (element and row
  forms), `take(axis)`, multi-axis `fancy({rows, cols})` with
  broadcasting index arrays, `put()`, `add_at()` (accumulating scatter —
  particle deposition/histograms), `argwhere()`, `where_indices()`,
  `roll()`. Advanced indexing returns copies, like NumPy.
- **FFT** (`hknd::fft`): `fft ifft rfft irfft fft2 ifft2 fftshift
  ifftshift fftfreq rfftfreq`, axis + length (truncate/zero-pad) +
  norm modes (`Backward/Forward/Ortho`), NumPy conventions.
- **Linear algebra**: `matmul/dot` (1-d/2-d/**batched**, broadcasting
  batch dims), `inner outer cross diag trace kron tensordot einsum`,
  `linalg::solve inv det slogdet norm cholesky qr svd eigh eig lstsq
  pinv matrix_rank cond` — all built-in (Householder QR, one-sided
  Jacobi SVD, cyclic Jacobi eigh, Hessenberg + shifted QR eig with
  complex eigenvalues).
- **Statistics/signal**: `median percentile quantile ptp histogram
  bincount cov corrcoef average gradient interp trapz convolve
  correlate`, windows (`hanning hamming blackman bartlett kaiser`),
  `searchsorted digitize`, NaN-aware reductions.
- **Manipulation**: `tile repeat pad` (constant/edge/reflect/wrap),
  `split array_split atleast_1d/2d/3d broadcast_to swapaxes moveaxis
  rot90 fliplr flipud`, `argsort(axis)`, `logspace geomspace`.
- **Polynomials**: `polyval polyadd polysub polymul polydiv polyder
  polyint polyfit roots vander`.
- **Random**: `Generator` class — uniform/normal/exponential/gamma/
  beta/chisquare/t/F/cauchy/laplace/logistic/weibull/triangular/
  poisson/binomial/geometric, `choice shuffle permutation`,
  `multivariate_normal`.
- **Threading** in elementwise ops, sum, count_nonzero, matmul rows,
  fancy gather, mask select, FFT lines.
- **File I/O**: `.npy` read/write (verified both directions against
  NumPy 1.26.4, incl. Fortran order and complex128), `savetxt/loadtxt`.
- **C ABI**: `hknd_create/from_data/free/data/add/sub/mul/div/matmul/
  sum/mean/rfft_magnitude`, dtype dispatch f64/f32/i64/i32. Demos in C
  and Python-ctypes (no NumPy needed on the Python side).
- NumPy-style allocation cache for large blocks
  (`set_allocation_cache_limit(0)` disables, `clear_allocation_cache()`
  returns memory to the OS).

## What it does not have yet

What remains is a build list, not optional extras: GPU backend,
datetime, string/object dtypes, masked arrays, structured arrays.
`rfft` uses the packed half-size algorithm for even lengths.
`einsum` fast-paths matmul/dot/transpose/trace/outer patterns and
falls back to a universal-correct path for the rest.
`load_npy<T>` is dtype-strict and says so when it throws.

## Performance (honest scorecard)

Best-of-N, `-O3 -march=native`, shared build VM (AMD EPYC, 4 visible
cores, throttled — absolute numbers are this-machine-only). HKND uses
4 threads on large ops; NumPy elementwise is single-threaded, and this
machine's NumPy links reference BLAS for matmul.

| workload | HKND | NumPy 1.26.4 |
|---|---|---|
| add, 16M doubles | **8.1 ms** (14.2 serial) | 21.2 ms |
| sum, 16M doubles | **3.0 ms** | 8.8 ms |
| broadcast add 1024×1024 + (1024,) | **0.25 ms** | 0.98 ms |
| boolean mask select, 4M | **9.8 ms** | 38.9 ms |
| matmul 512×512 | **19.1 ms** built-in | 97.3 ms |
| matmul 1024×1024 | **222 ms** built-in | 734 ms |
| fancy gather, 1M indices | **6.1 ms** | 7.1 ms |
| FFT 2^20 | 65.9 ms | **48.5 ms** |
| rFFT 2^20 (packed) | 40.7 ms | **23.7 ms** |
| FFT 999983 (prime) | 541 ms | **320 ms** |

Read it straight: HKND wins where threading + allocation cache +
packed-panel matmul apply, and the matmul row is flattered by reference
BLAS (a proper OpenBLAS NumPy would be far faster there — and HKND
would auto-detect and use that same BLAS). NumPy still wins FFT
(pocketfft is excellent); gather flipped to HKND in v0.4
(prefetch + thread pool). Those are known gaps with
known causes, on the list.

## Build / test / bench

```bash
./build.sh          # 218 tests + C ABI demo + Python ctypes demo + C++ demo
./build.sh fuzz     # differential fuzz vs NumPy (1500 random cases)
./build.sh bench    # + benchmarks, same workloads in NumPy if present
```

Or CMake: `cmake -B build && cmake --build build && ctest --test-dir build`
(builds `libhknd_c` shared library too). Link `-pthread` on Linux;
`libdl` is linked via CMake for BLAS auto-detection.

Verified: 218/218 tests, **7,300 differential fuzz cases vs NumPy
across 5 seeds, zero failures** (broadcasting, slicing, matmul,
FFT/rFFT, fancy/mask indexing, QR/SVD/eigh/eig/solve, pad/tile/
repeat, percentile, convolve), AddressSanitizer + UBSan clean,
ThreadSanitizer clean (thread pool included), `.npy` interop both directions, FFT checked against NumPy
reference values (max error ~1e-13 at length 100, ~8e-13 at prime
length 97). Not yet compiled with MSVC — the Victus build is the next
hardware gate; nothing GNU-specific is used and the Windows BLAS
auto-detect path (LoadLibrary) is written but unproven there.

## License

MIT — Copyright (c) 2026 Hyper Kasual Ent. See [LICENSE](LICENSE).
