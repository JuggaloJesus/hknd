// HKND demo — the NumPy workflow, in C++.
#include <hknd/hknd.hpp>

#include <iostream>

using namespace hknd;

int main() {
    std::cout << "HKND " << version() << "\n\n";

    auto a = arange<double>(0, 12).reshape({3, 4});
    std::cout << "a =\n" << a << "\n\n";
    std::cout << "a * 2 + 1 =\n" << (a * 2.0 + 1.0) << "\n\n";
    std::cout << "a + row vector (broadcast) =\n"
              << (a + ndarray<double>({10, 20, 30, 40})) << "\n\n";
    std::cout << "column sums: " << a.sum(0) << "\n";
    std::cout << "row means:   " << a.mean(1) << "\n\n";
    std::cout << "a @ a.T =\n" << matmul(a, a.T()) << "\n\n";

    // A 2-d Gaussian field, the way you'd build one for a sim grid.
    auto axis = linspace(-2, 2, 9);
    auto [x, y] = meshgrid(axis, axis);
    auto field = exp(-(x * x + y * y));
    std::cout << "Gaussian field (9x9), sum = " << field.sum()
              << ", max = " << field.max() << "\n\n";

    // Masking with where().
    auto clipped = where(field > 0.5, field, 0.0);
    std::cout << "cells above 0.5: " << (field > 0.5).count_nonzero()
              << ", clipped sum = " << clipped.sum() << "\n\n";

    // Linear solve.
    auto A = array2d<double>({{3, 1}, {1, 2}});
    auto sol = linalg::solve(A, ndarray<double>({9, 8}));
    std::cout << "solve [[3,1],[1,2]] x = [9,8]  ->  x = " << sol << "\n\n";

    // FFT: find the dominant frequency in a two-tone signal.
    auto tt = arange<double>(0, 1024) / 1024.0;  // 1 second, 1024 Hz
    auto signal = sin(tt * (2 * 3.141592653589793 * 50)) * 1.0 +
                  sin(tt * (2 * 3.141592653589793 * 120)) * 0.5;
    auto spectrum = abs(fft::rfft(signal));
    auto freqs = fft::rfftfreq(1024, 1.0 / 1024);
    std::cout << "dominant tone: " << freqs.flat(spectrum.argmax())
              << " Hz (expect 50)\n\n";

    // Fancy indexing.
    std::cout << "a[[2,0]] =\n" << a[ndarray<int64_t>({2, 0})] << "\n";
    std::cout << "a[a > 5] = " << a[a > 5.0] << "\n\n";

    // Real .npy file — np.load() can read this.
    save_npy("demo_field.npy", field);
    auto back = load_npy<double>("demo_field.npy");
    std::cout << "saved demo_field.npy, round-trip equal: "
              << (array_equal(field, back) ? "yes" : "NO") << "\n";
    return 0;
}
