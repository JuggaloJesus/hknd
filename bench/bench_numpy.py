"""Same workloads as bench.cpp, in NumPy, for an honest comparison."""
import time
import numpy as np


def best_ms(f, reps):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        best = min(best, (time.perf_counter() - t0) * 1000)
    return best


rng = np.random.default_rng(1)
N = 16_000_000
a = rng.random(N)
b = rng.random(N)
print(f"numpy {np.__version__}")
print(f"add 16M doubles   numpy {best_ms(lambda: a + b, 7):7.2f} ms")
print(f"sum 16M doubles   numpy {best_ms(lambda: a.sum(), 7):7.2f} ms")

grid = rng.random((1024, 1024))
row = rng.random(1024)
print(f"broadcast add 1024x1024 + (1024,)   numpy "
      f"{best_ms(lambda: grid + row, 15):7.2f} ms")
print(f"strided add 1024x1024 + transpose   numpy "
      f"{best_ms(lambda: grid + grid.T, 15):7.2f} ms")

for n in (256, 512, 1024):
    A = rng.random((n, n))
    B = rng.random((n, n))
    ms = best_ms(lambda: A @ B, 3 if n >= 1024 else 7)
    print(f"matmul {n:4d} x {n:4d}   numpy {ms:8.2f} ms  "
          f"({2.0*n**3/(ms/1000)/1e9:5.2f} GFLOPS)")

sig = rng.standard_normal(1 << 20)
print(f"fft 2^20 doubles   numpy {best_ms(lambda: np.fft.fft(sig), 7):7.2f} ms")
print(f"rfft 2^20 doubles   numpy {best_ms(lambda: np.fft.rfft(sig), 7):7.2f} ms")
sig_odd = rng.standard_normal(999983)
print(f"fft 999983 (prime)   numpy {best_ms(lambda: np.fft.fft(sig_odd), 3):7.2f} ms")
big = rng.random(4_000_000)
idx = rng.integers(0, 4_000_000, 1_000_000)
print(f"fancy gather 1M indices   numpy {best_ms(lambda: big[idx], 15):7.2f} ms")
mask = big > 0.5
print(f"boolean mask select 4M   numpy {best_ms(lambda: big[mask], 7):7.2f} ms")
