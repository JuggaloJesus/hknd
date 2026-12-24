// HKND benchmarks. Best-of-N wall time, single thread, -O3 -march=native.
#include <hknd/hknd.hpp>

#include <chrono>
#include <cstdio>
#include <vector>

using namespace hknd;
using Clock = std::chrono::steady_clock;

template <typename F>
double best_ms(F&& f, int reps) {
    double best = 1e100;
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        f();
        auto t1 = Clock::now();
        best = std::min(
            best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

int main() {
    std::printf("hknd threads: %d (blas_available: %s)\n",
                get_num_threads(), blas_available() ? "yes" : "no");
    const int64_t N = 16'000'000;
    auto a = random_uniform({N}, 0, 1, 1);
    auto b = random_uniform({N}, 0, 1, 2);
    volatile double sink = 0;

    double hk_add = best_ms([&] { auto c = a + b; sink += c.flat(0); }, 7);
    std::vector<double> va(a.to_vector()), vb(b.to_vector()),
        vc(static_cast<size_t>(N));
    double raw_pre = best_ms(
        [&] {
            const double* __restrict__ pa = va.data();
            const double* __restrict__ pb = vb.data();
            double* __restrict__ pc = vc.data();
            for (int64_t i = 0; i < N; ++i) pc[i] = pa[i] + pb[i];
            sink += vc[0];
        },
        7);
    double raw_alloc = best_ms(
        [&] {
            std::vector<double> out(static_cast<size_t>(N));
            const double* __restrict__ pa = va.data();
            const double* __restrict__ pb = vb.data();
            double* __restrict__ pc = out.data();
            for (int64_t i = 0; i < N; ++i) pc[i] = pa[i] + pb[i];
            sink += out[0];
        },
        7);
    std::printf("add 16M doubles   hknd %7.2f ms | raw loop prealloc %7.2f ms | "
                "raw loop +alloc %7.2f ms\n",
                hk_add, raw_pre, raw_alloc);

    double hk_sum = best_ms([&] { sink += a.sum(); }, 7);
    double raw_sum = best_ms(
        [&] {
            double s = 0;
            const double* __restrict__ pa = va.data();
            for (int64_t i = 0; i < N; ++i) s += pa[i];
            sink += s;
        },
        7);
    std::printf("sum 16M doubles   hknd %7.2f ms | raw loop %7.2f ms\n", hk_sum,
                raw_sum);

    auto grid = random_uniform({1024, 1024}, 0, 1, 3);
    auto rowv = random_uniform({1024}, 0, 1, 4);
    double hk_bcast =
        best_ms([&] { auto c = grid + rowv; sink += c.flat(0); }, 15);
    std::printf("broadcast add 1024x1024 + (1024,)   hknd %7.2f ms\n",
                hk_bcast);

    double hk_transpose = best_ms(
        [&] { auto c = grid + grid.T(); sink += c.flat(0); }, 15);
    std::printf("strided add 1024x1024 + transpose   hknd %7.2f ms\n",
                hk_transpose);

    for (int64_t n : {256, 512, 1024}) {
        auto A = random_uniform({n, n}, 0, 1, 5);
        auto B = random_uniform({n, n}, 0, 1, 6);
        int reps = n >= 1024 ? 3 : 7;
        double ms = best_ms([&] { auto C = matmul(A, B); sink += C.flat(0); },
                            reps);
        double gflops = 2.0 * n * n * n / (ms / 1000.0) / 1e9;
        std::printf("matmul %4lld x %4lld   hknd %8.2f ms  (%5.2f GFLOPS, "
                    "auto path)\n",
                    (long long)n, (long long)n, ms, gflops);
    }
    {
        int saved = get_num_threads();
        set_use_blas(false);
        set_num_threads(1);
        double serial_add = best_ms([&] { auto c = a + b; sink += c.flat(0); }, 5);
        auto A = random_uniform({512, 512}, 0, 1, 5);
        auto B = random_uniform({512, 512}, 0, 1, 6);
        double serial_mm = best_ms([&] { auto C = matmul(A, B); sink += C.flat(0); }, 5);
        set_num_threads(saved);
        double threaded_mm = best_ms([&] { auto C = matmul(A, B); sink += C.flat(0); }, 5);
        std::printf("add 16M serial (1 thread)   hknd %7.2f ms\n", serial_add);
        std::printf("matmul 512 built-in serial %7.2f ms | built-in threaded(%d) %7.2f ms\n",
                    serial_mm, saved, threaded_mm);
        if (blas_available()) {
            set_use_blas(false);
            double builtin = best_ms([&] { auto C = matmul(A, B); sink += C.flat(0); }, 5);
            set_use_blas(true);
            double via_blas = best_ms([&] { auto C = matmul(A, B); sink += C.flat(0); }, 5);
            std::printf("matmul 512 built-in %7.2f ms | auto path %7.2f ms "
                        "(blas_auto_selected: %s)\n",
                        builtin, via_blas,
                        blas_auto_selected() ? "yes" : "no, built-in won "
                        "calibration");
        }
    }
    auto sig = random_normal({1 << 20}, 0, 1, 9);
    double hk_fft = best_ms(
        [&] { auto F = fft::fft(sig); sink += F.flat(0).real(); }, 7);
    std::printf("fft 2^20 doubles   hknd %7.2f ms\n", hk_fft);
    double hk_rfft = best_ms(
        [&] { auto F = fft::rfft(sig); sink += F.flat(0).real(); }, 7);
    std::printf("rfft 2^20 doubles (packed)   hknd %7.2f ms\n", hk_rfft);
    auto sig_odd = random_normal({999983}, 0, 1, 10);  // prime length
    double hk_fft_prime = best_ms(
        [&] { auto F = fft::fft(sig_odd); sink += F.flat(0).real(); }, 3);
    std::printf("fft 999983 (prime, Bluestein)   hknd %7.2f ms\n",
                hk_fft_prime);

    auto big = random_uniform({4000000}, 0, 1, 11);
    auto idx = randint({1000000}, 0, 4000000, 12);
    double hk_take =
        best_ms([&] { auto g = big[idx]; sink += g.flat(0); }, 15);
    std::printf("fancy gather 1M indices   hknd %7.2f ms\n", hk_take);
    auto mask = big > 0.5;
    double hk_mask =
        best_ms([&] { auto g = big[mask]; sink += g.flat(0); }, 7);
    std::printf("boolean mask select 4M   hknd %7.2f ms\n", hk_mask);

    std::printf("(sink=%f)\n", (double)sink);
    return 0;
}
