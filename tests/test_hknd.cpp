// HKND v0.1 test suite — no framework, exits nonzero on any failure.
#include <hknd/hknd.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace hknd;

static int passed = 0, failed = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (cond) { ++passed; }                                         \
        else {                                                          \
            ++failed;                                                   \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)
#define CHECK_THROWS(expr)                                              \
    do {                                                                \
        bool threw_ = false;                                            \
        try { expr; } catch (const std::exception&) { threw_ = true; }  \
        CHECK(threw_);                                                  \
    } while (0)
static bool near(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

int main() {
    std::printf("HKND %s tests\n", version());

    // Construction / factories
    auto a = arange<double>(0, 12).reshape({3, 4});
    CHECK(a.ndim() == 2 && a.shape()[0] == 3 && a.shape()[1] == 4);
    CHECK(a(2, 3) == 11 && a(-1, -1) == 11);
    CHECK(near(ones({2, 3}).sum(), 6));
    CHECK(near(zeros({5}).sum(), 0));
    CHECK(near(full({2, 2}, 7.0).sum(), 28));
    auto ls = linspace(0, 1, 5);
    CHECK(near(ls.flat(0), 0) && near(ls.flat(2), 0.5) && near(ls.flat(4), 1));
    CHECK(near(eye(3).sum(), 3) && near(trace(eye(4)), 4));
    ndarray<double> v = {1, 2, 3};
    CHECK(v.size() == 3 && v.flat(2) == 3);
    auto m = array2d<double>({{1, 2}, {3, 4}});
    CHECK(m(1, 0) == 3);
    CHECK_THROWS(array2d<double>({{1, 2}, {3}}));
    CHECK(arange<int64_t>(5).sum() == 10);
    CHECK(arange<double>(10, 0, -3).size() == 4);

    // Elementwise + broadcasting
    auto b = a * 2.0 + 1.0;
    CHECK(b(0, 0) == 1 && b(2, 3) == 23);
    auto row = ndarray<double>({10, 20, 30, 40});
    auto c = a + row;  // (3,4) + (4,)
    CHECK(c(0, 0) == 10 && c(2, 3) == 51);
    auto col = ndarray<double>(Shape{3, 1}, std::vector<double>{100, 200, 300});
    auto d = a + col;  // (3,4) + (3,1)
    CHECK(d(0, 0) == 100 && d(2, 3) == 311);
    CHECK_THROWS(a + ndarray<double>({1, 2, 3}));  // (3,4) vs (3,) invalid
    CHECK(near((2.0 * v).sum(), 12));
    CHECK(near((10.0 - v).flat(0), 9));
    auto e = v.copy();
    e += 5.0;
    CHECK(e.flat(0) == 6);
    e *= v;
    CHECK(e.flat(1) == 14);
    CHECK(near((-v).flat(0), -1));

    // Comparisons / masks / where
    Mask mask = a > 5.0;
    CHECK(mask.count_nonzero() == 6);
    CHECK(mask.all() == false && mask.any() == true);
    auto w = where(mask, a, 0.0);
    CHECK(w(0, 0) == 0 && w(2, 3) == 11);
    CHECK(logical_and(mask, a < 8.0).count_nonzero() == 2);
    CHECK(logical_not(mask).count_nonzero() == 6);
    CHECK(nonzero(v > 1.0).size() == 2);

    // Views alias; copy does not
    auto sub = a.slice(0, 1, 3).slice(1, 2, 4);
    CHECK(sub.shape()[0] == 2 && sub.shape()[1] == 2 && sub(0, 0) == 6);
    sub(0, 0) = 999;
    CHECK(a(1, 2) == 999);  // view writes through
    a(1, 2) = 6;
    auto cp = a.copy();
    cp(0, 0) = -1;
    CHECK(a(0, 0) == 0);
    auto t = a.T();
    CHECK(t.shape()[0] == 4 && t.shape()[1] == 3 && t(3, 2) == 11);
    t(0, 1) = 777;
    CHECK(a(1, 0) == 777);
    a(1, 0) = 4;
    CHECK(a[1](2) == 6);              // row view
    CHECK(a.select(1, 0).flat(2) == 8);  // column
    auto stepped = arange<double>(0, 10).slice(0, Range(0, 10, 2));
    CHECK(stepped.size() == 5 && stepped.flat(4) == 8);
    auto rev = flip(arange<double>(0, 5));
    CHECK(rev.flat(0) == 4 && rev.flat(4) == 0);
    CHECK(a.reshape({-1}).size() == 12);
    CHECK(a.reshape({2, -1}).shape()[1] == 6);
    CHECK_THROWS(a.reshape({5, 5}));
    CHECK_THROWS(a(9, 0));
    CHECK(expand_dims(v, 0).shape()[0] == 1);
    CHECK(squeeze(expand_dims(v, 1)).size() == 3);

    // Reductions
    CHECK(near(a.sum(), 66));
    CHECK(near(a.mean(), 5.5));
    CHECK(a.min() == 0 && a.max() == 11);
    CHECK(a.argmin() == 0 && a.argmax() == 11);
    CHECK(near(ndarray<double>({2, 4, 4, 4, 5, 5, 7, 9}).std(), 2.0));
    auto colsum = a.sum(0);
    CHECK(colsum.size() == 4 && colsum.flat(0) == 12 && colsum.flat(3) == 21);
    auto rowmean = a.mean(1);
    CHECK(near(rowmean.flat(0), 1.5) && near(rowmean.flat(2), 9.5));
    CHECK(a.min(1).flat(2) == 8 && a.max(0).flat(0) == 8);
    CHECK(a.sum(1, true).shape()[1] == 1);
    CHECK(near(a.std_axis(1).flat(0), std::sqrt(1.25)));

    // Ufuncs
    CHECK(near(sqrt(ndarray<double>({4, 9})).flat(1), 3));
    CHECK(near(exp(zeros({3})).flat(0), 1));
    CHECK(near(log(exp(ones({2}))).flat(0), 1));
    CHECK(near(pow(ndarray<double>({2, 3}), 2.0).flat(1), 9));
    CHECK(near(abs(ndarray<double>({-3, 3})).flat(0), 3));
    CHECK(near(clip(arange<double>(0, 5), 1.0, 3.0).sum(), 1 + 1 + 2 + 3 + 3));
    CHECK(isnan(ndarray<double>({0.0 / 1.0, std::nan("")})).count_nonzero() == 1);

    // Matmul / linalg
    auto A = array2d<double>({{1, 2}, {3, 4}});
    auto B = array2d<double>({{5, 6}, {7, 8}});
    auto C = matmul(A, B);
    CHECK(C(0, 0) == 19 && C(0, 1) == 22 && C(1, 0) == 43 && C(1, 1) == 50);
    CHECK(near(inner(ndarray<double>({1, 2, 3}),
                      ndarray<double>({4, 5, 6})), 32));
    auto mv = matmul(A, ndarray<double>({1, 1}));
    CHECK(mv.flat(0) == 3 && mv.flat(1) == 7);
    auto vm = matmul(ndarray<double>({1, 1}), A);
    CHECK(vm.flat(0) == 4 && vm.flat(1) == 6);
    CHECK_THROWS(matmul(A, array2d<double>({{1, 2, 3}})));
    CHECK(outer(ndarray<double>({1, 2}), ndarray<double>({3, 4}))(1, 1) == 8);
    auto cr = cross(ndarray<double>({1, 0, 0}), ndarray<double>({0, 1, 0}));
    CHECK(cr.flat(2) == 1);
    auto x = linalg::solve(A, ndarray<double>({5, 11}));
    CHECK(near(x.flat(0), 1) && near(x.flat(1), 2));
    CHECK(allclose(matmul(A, linalg::inv(A)), eye(2), 1e-9, 1e-9));
    CHECK(near(linalg::det(A), -2));
    CHECK(near(linalg::norm(ndarray<double>({3, 4})), 5));
    CHECK_THROWS(linalg::solve(array2d<double>({{1, 2}, {2, 4}}),
                               ndarray<double>({1, 2})));

    auto dg = diag(ndarray<double>({5, 6, 7}));
    CHECK(dg(0, 0) == 5 && dg(0, 1) == 0 && dg(2, 2) == 7);
    CHECK(diagonal(dg).flat(1) == 6);
    auto colb = col + a;  // (3,1) + (3,4): broadcast on the left operand
    CHECK(colb(2, 3) == 311);

    // Shape ops / ordering
    auto cat = concatenate({v, v}, 0);
    CHECK(cat.size() == 6 && cat.flat(5) == 3);
    auto stk = stack({v, v});
    CHECK(stk.shape()[0] == 2 && stk.shape()[1] == 3);
    CHECK(vstack({v, v}).shape()[0] == 2);
    CHECK(hstack({A, B}).shape()[1] == 4);
    auto unsorted = ndarray<double>({3, 1, 2});
    CHECK(sort(unsorted).flat(0) == 1);
    CHECK(argsort(unsorted).flat(0) == 1);
    CHECK(cumsum(v).flat(2) == 6);
    CHECK(diff(ndarray<double>({1, 4, 9})).flat(1) == 5);
    CHECK(unique(ndarray<double>({2, 1, 2, 3, 1})).size() == 3);
    auto grid = meshgrid(arange<double>(0, 3), arange<double>(0, 2));
    CHECK(grid.first.shape()[0] == 2 && grid.first(1, 2) == 2);
    CHECK(grid.second(1, 2) == 1);
    CHECK(array_equal(sort(unsorted), ndarray<double>({1, 2, 3})));
    CHECK(allclose(v, v + 1e-9));

    // Random determinism + range
    auto r1 = random_uniform({1000}, 0, 1, 42);
    auto r2 = random_uniform({1000}, 0, 1, 42);
    CHECK(array_equal(r1, r2));
    CHECK(r1.min() >= 0 && r1.max() < 1);
    CHECK(near(r1.mean(), 0.5, 0.05));
    auto rn = random_normal({20000}, 0, 1, 7);
    CHECK(near(rn.mean(), 0, 0.05) && near(rn.std(), 1, 0.05));
    auto ri = randint({1000}, 0, 6, 3);
    CHECK(ri.min() >= 0 && ri.max() < 6);

    // .npy round trip (C order, several dtypes)
    save_npy("test_a.npy", a);
    auto a2 = load_npy<double>("test_a.npy");
    CHECK(array_equal(a, a2));
    auto ai = arange<int64_t>(0, 6).reshape({2, 3});
    save_npy("test_i.npy", ai);
    CHECK(array_equal(ai, load_npy<int64_t>("test_i.npy")));
    auto af = a.astype<float>();
    save_npy("test_f.npy", af);
    CHECK(array_equal(af, load_npy<float>("test_f.npy")));
    CHECK_THROWS(load_npy<float>("test_a.npy"));  // dtype mismatch is loud
    save_npy("test_t.npy", a.T());  // non-contiguous view saves logical order
    CHECK(array_equal(a.T(), load_npy<double>("test_t.npy")));

    // Fortran-order .npy crafted by hand (as NumPy would write order='F')
    {
        std::ofstream out("test_fortran.npy", std::ios::binary);
        std::string header =
            "{'descr': '<f8', 'fortran_order': True, 'shape': (2, 3), }";
        size_t total = 10 + header.size() + 1;
        header.append((64 - total % 64) % 64, ' ');
        header.push_back('\n');
        out.write("\x93NUMPY\x01\x00", 8);
        uint16_t hlen = static_cast<uint16_t>(header.size());
        out.write(reinterpret_cast<const char*>(&hlen), 2);
        out.write(header.data(), header.size());
        // Column-major payload for [[1,2,3],[4,5,6]]
        double payload[] = {1, 4, 2, 5, 3, 6};
        out.write(reinterpret_cast<const char*>(payload), sizeof(payload));
        out.close();
        auto f = load_npy<double>("test_fortran.npy");
        CHECK(f(0, 0) == 1 && f(0, 2) == 3 && f(1, 0) == 4 && f(1, 2) == 6);
    }

    // Text round trip
    savetxt("test_a.txt", a);
    CHECK(allclose(a, loadtxt("test_a.txt"), 0, 1e-12));

    // Allocation cache reuses freed large blocks (NumPy-style)
    {
        clear_allocation_cache();
        const double* first = nullptr;
        {
            auto big = ones({2'000'000});
            first = big.data();
        }
        CHECK(allocation_cache_bytes() >= 2'000'000 * sizeof(double));
        auto big2 = ones({2'000'000});
        CHECK(big2.data() == first);
        clear_allocation_cache();
        CHECK(allocation_cache_bytes() == 0);
    }


    // ---- v0.2: complex ----
    ndarray<std::complex<double>> z(
        Shape{2},
        std::vector<std::complex<double>>{{1, 2}, {3, -4}});
    CHECK(near(abs(z).flat(1), 5));
    CHECK(near(real(z).flat(0), 1) && near(imag(z).flat(1), -4));
    CHECK(near(conj(z).flat(0).imag(), -2));
    CHECK(near(z.sum().real(), 4) && near(z.sum().imag(), -2));
    CHECK(near(z.mean().real(), 2));
    CHECK(near((z * 2.0).flat(0).imag(), 4));
    save_npy("test_z.npy", z);
    CHECK(array_equal(z, load_npy<std::complex<double>>("test_z.npy")));

    // ---- v0.2: FFT ----
    auto delta = ndarray<double>({1, 0, 0, 0});
    CHECK(near(abs(fft::fft(delta)).sum(), 4));  // flat spectrum
    auto const_sig = ones({8});
    auto Fconst = fft::fft(const_sig);
    CHECK(near(Fconst.flat(0).real(), 8));
    CHECK(near(abs(Fconst).sum(), 8));  // all energy in DC bin
    // Reference values from NumPy (length 5: Bluestein path)
    auto F5 = fft::fft(ndarray<double>({1, 2, 3, 4, 5}));
    const std::complex<double> ref5[] = {
        {15, 0}, {-2.5, 3.44095480117793}, {-2.5, 0.812299240582266},
        {-2.5, -0.812299240582266}, {-2.5, -3.44095480117793}};
    for (int i = 0; i < 5; ++i)
        CHECK(std::abs(F5.flat(i) - ref5[i]) < 1e-12);
    // Reference values from NumPy (length 6)
    auto F6 = fft::fft(ndarray<double>({1, 0.5, -2, 3, 0, 1}));
    const std::complex<double> ref6[] = {
        {3.5, 0}, {-0.25, 2.1650635094611}, {4.25, -1.29903810567666},
        {-5.5, 0}, {4.25, 1.29903810567666}, {-0.25, -2.1650635094611}};
    for (int i = 0; i < 6; ++i)
        CHECK(std::abs(F6.flat(i) - ref6[i]) < 1e-12);
    // Round trips: power of two, composite, prime (Bluestein)
    for (int64_t n : {64, 100, 97, 1, 2, 3}) {
        auto sig = random_normal({n}, 0, 1, 11);
        auto back = real(fft::ifft(fft::fft(sig)));
        CHECK(abs(back - sig).max() < 1e-10);
    }
    // Parseval + ortho norm
    auto sig64 = random_normal({64}, 0, 1, 5);
    double e_time = (sig64 * sig64).sum();
    auto Fo = fft::fft(sig64, -1, -1, fft::Norm::Ortho);
    CHECK(near((abs(Fo) * abs(Fo)).sum(), e_time, 1e-9));
    CHECK(abs(real(fft::ifft(Fo, -1, -1, fft::Norm::Ortho)) - sig64)
              .max() < 1e-12);
    // Sine peak lands in the right bin
    auto tt = arange<double>(0, 256);
    auto sine = sin(tt * (2 * 3.141592653589793 * 8 / 256));
    CHECK(abs(fft::rfft(sine)).argmax() == 8);  // rfft: no mirror peak
    // n truncate / zero-pad
    CHECK(fft::fft(ndarray<double>({1, 2, 3, 4}), 2).size() == 2);
    auto padded = fft::fft(ndarray<double>({1, 0}), 4);
    CHECK(padded.size() == 4 && near(abs(padded).sum(), 4));
    // Axis FFT on a 2-d array (columns)
    auto cols = fft::fft(a, -1, 0);
    CHECK(cols.shape()[0] == 3 && cols.shape()[1] == 4);
    CHECK(abs(real(fft::ifft(cols, -1, 0)) - a).max() < 1e-12);
    // rfft / irfft, even and odd lengths
    for (int64_t n : {100, 101}) {
        auto sig = random_normal({n}, 0, 1, 13);
        auto R = fft::rfft(sig);
        CHECK(R.size() == n / 2 + 1);
        CHECK(abs(fft::irfft(R, n) - sig).max() < 1e-10);
    }
    // fft2 round trip
    auto img = random_normal({16, 24}, 0, 1, 17);
    CHECK(abs(real(fft::ifft2(fft::fft2(img))) - img).max() < 1e-11);
    // Shifts and frequencies
    auto shifted = fft::fftshift(fft::fft(const_sig));
    CHECK(abs(shifted).argmax() == 4);
    CHECK(array_equal(fft::ifftshift(fft::fftshift(a)), a));
    auto freqs = fft::fftfreq(8, 0.5);
    CHECK(near(freqs.flat(1), 0.25) && near(freqs.flat(4), -1.0));
    auto rfreqs = fft::rfftfreq(7, 0.5);
    CHECK(rfreqs.size() == 4 && near(rfreqs.flat(3), 0.857142857142857, 1e-12));

    // ---- v0.2: fancy indexing ----
    ndarray<int64_t> rows_idx = {2, 0, 0};
    auto gathered = a[rows_idx];
    CHECK(gathered.shape()[0] == 3 && gathered(0, 0) == 8 &&
          gathered(1, 3) == 3);
    CHECK(a[ndarray<int64_t>({-1})](0, 0) == 8);  // negative index
    CHECK_THROWS(a[ndarray<int64_t>({3})]);
    auto col_gather = take(a, ndarray<int64_t>({3, 1}), 1);
    CHECK(col_gather.shape()[1] == 2 && col_gather(0, 0) == 3 &&
          col_gather(2, 1) == 9);
    auto idx2d = array2d<int64_t>({{0, 2}, {1, 1}});
    auto take2d = take(a, idx2d, 0);
    CHECK(take2d.ndim() == 3 && take2d(0, 1, 0) == 8);
    // Multi-axis fancy with broadcasting index arrays
    auto diag_vals = fancy(a, {ndarray<int64_t>({0, 1, 2}),
                               ndarray<int64_t>({0, 1, 2})});
    CHECK(diag_vals.size() == 3 && diag_vals.flat(2) == 10);
    auto grid_idx = fancy(a, {ndarray<int64_t>(Shape{3, 1},
                                                std::vector<int64_t>{0, 1, 2}),
                              ndarray<int64_t>({0, 3})});
    CHECK(grid_idx.shape()[0] == 3 && grid_idx.shape()[1] == 2 &&
          grid_idx(2, 1) == 11);
    auto partial = fancy(a, {ndarray<int64_t>({2, 0})});
    CHECK(partial.shape()[0] == 2 && partial(0, 0) == 8);
    // Boolean mask indexing, both forms
    auto big_vals = a[a > 5.0];
    CHECK(big_vals.size() == 6 && big_vals.flat(0) == 6);
    auto row_mask = a[ndarray<uint8_t>({1, 0, 1})];
    CHECK(row_mask.shape()[0] == 2 && row_mask(1, 0) == 8);
    CHECK_THROWS(boolean_index(a, Mask(Shape{5})));
    // put / add_at
    auto target = zeros({3, 4});
    put(target, ndarray<int64_t>({0, 2}), 9.0);
    CHECK(target(0, 0) == 9 && target(1, 0) == 0 && target(2, 3) == 9);
    auto vec = zeros({5});
    put(vec, ndarray<int64_t>({1, 3}), ndarray<double>({7, 8}));
    CHECK(vec.flat(1) == 7 && vec.flat(3) == 8);
    auto hist = zeros({5});
    add_at(hist, ndarray<int64_t>({1, 1, 3, 1}), 1.0);
    CHECK(hist.flat(1) == 3 && hist.flat(3) == 1);
    auto deposit = zeros({2, 3});
    add_at(deposit, ndarray<int64_t>({0, 0, 1}),
           array2d<double>({{1, 1, 1}, {2, 2, 2}, {5, 5, 5}}));
    CHECK(deposit(0, 0) == 3 && deposit(1, 2) == 5);
    // argwhere / where_indices / roll
    auto coords = argwhere(a > 9.0);
    CHECK(coords.shape()[0] == 2 && coords(0, 0) == 2 && coords(0, 1) == 2);
    auto wi = where_indices(a > 9.0);
    CHECK(wi.size() == 2 && wi[0].flat(1) == 2 && wi[1].flat(1) == 3);
    auto rolled = roll(ndarray<double>({1, 2, 3, 4}), 1);
    CHECK(rolled.flat(0) == 4 && rolled.flat(1) == 1);
    CHECK(array_equal(roll(a, 4, 1), a));


    // ---- v0.2: threading (results must match serial) ----
    {
        int saved_threads = get_num_threads();
        auto big1 = random_uniform({1 << 19}, 0, 1, 21);
        auto big2 = random_uniform({1 << 19}, 0, 1, 22);
        set_num_threads(1);
        auto serial_add = big1 + big2;
        double serial_sum = big1.sum();
        auto serial_mask = big1[big1 > 0.5];
        auto idx_big = randint({300000}, 0, 1 << 19, 23);
        auto serial_gather = big1[idx_big];
        auto mA = random_uniform({256, 256}, 0, 1, 24);
        auto mB = random_uniform({256, 256}, 0, 1, 25);
        auto serial_mm = matmul(mA, mB);
        auto img2 = random_normal({128, 256}, 0, 1, 26);
        auto serial_fft2 = fft::fft2(img2);
        set_num_threads(4);
        CHECK(array_equal(big1 + big2, serial_add));
        CHECK(near(big1.sum(), serial_sum, 1e-6));
        CHECK(array_equal(big1[big1 > 0.5], serial_mask));
        CHECK(array_equal(big1[idx_big], serial_gather));
        CHECK(array_equal(matmul(mA, mB), serial_mm));
        CHECK(abs(fft::fft2(img2) - serial_fft2).max() < 1e-9);
        CHECK(big1.count_nonzero() == (1 << 19));
        set_num_threads(saved_threads);
    }

    // ---- v0.2: optional BLAS ----
    std::printf("blas_available: %s\n", blas_available() ? "yes" : "no");
    if (blas_available()) {
        auto mA = random_uniform({200, 180}, 0, 1, 31);
        auto mB = random_uniform({180, 160}, 0, 1, 32);
        set_use_blas(false);
        auto builtin = matmul(mA, mB);
        set_use_blas(true);
        auto via_blas = matmul(mA, mB);
        CHECK(allclose(builtin, via_blas, 1e-9, 1e-9));
        auto fA = mA.astype<float>();
        auto fB = mB.astype<float>();
        set_use_blas(false);
        auto builtin_f = matmul(fA, fB);
        set_use_blas(true);
        CHECK(allclose(builtin_f, matmul(fA, fB), 1e-4, 1e-4));
    }


    // ---- v0.3 BUILD IT ALL ----
    {
        auto m = arange<double>(0, 6).reshape({2, 3});
        CHECK(near(tile(m, {2, 1}).sum(), 30));
        CHECK(near(repeat(m, 2, 1).sum(), 30));
        CHECK(pad(m, {{1, 1}, {1, 1}}).shape(0) == 4);
        CHECK(near(pad(m, {{0, 0}, {1, 1}}, PadMode::Edge).sum(), 25));
        CHECK(split(m, 2, 0).size() == 2);
        CHECK(array_split(arange<double>(0, 7), 3)[0].size() == 3);
        CHECK(atleast_2d(arange<double>(0, 3)).shape(0) == 1);
        CHECK(near(broadcast_to(array1d<double>({1, 2, 3}), {2, 3}).sum(), 12));
        CHECK(near(rot90(m).sum(), 15));
        CHECK(near(median(m), 2.5));
        CHECK(near(percentile(m, 75), 3.75));
        CHECK(histogram(m, 3).first.sum() == 6);
        CHECK(bincount(array1d<int64_t>({0, 1, 1, 2})).sum() == 4);
        CHECK(near(cov(m)(0, 0), 1.0));
        CHECK(near(corrcoef(m)(0, 1), 1.0));
        CHECK(near(gradient(arange<double>(0, 5) * 2.0)(2), 2.0));
        CHECK(near(trapz(arange<double>(0, 5)), 8.0));
        CHECK(near(convolve(array1d<double>({1, 2, 3}),
                            array1d<double>({0, 1, 0.5}))(2), 2.5));
        CHECK(near(hanning(5)(2), 1.0));
        CHECK(near(kaiser(5, 0.0)(2), 1.0));
        Generator gen(42);
        CHECK(std::fabs(gen.exponential({20000}, 2.0).mean() - 2.0) < 0.1);
        CHECK(std::fabs(gen.normal({20000}).mean()) < 0.05);
        CHECK(gen.permutation(10).sum() == 45);
        CHECK(gen.choice(m, {5}).size() == 5);
        CHECK(gen.poisson({1000}, 3.0).mean() > 2.5);
        auto A = array2d<double>({{4, 2}, {2, 3}});
        auto L = linalg::cholesky(A);
        CHECK(allclose(matmul(L, L.T()), A, 1e-12, 1e-12));
        auto B = array2d<double>({{1, 2, 3}, {4, 5, 6}, {7, 8, 10}, {2, 1, 0}});
        auto qr = linalg::qr(B);
        CHECK(allclose(matmul(qr.Q, qr.R), B, 1e-10, 1e-10));
        auto sv = linalg::svd(B);
        CHECK(near(sv.s(0), 17.47613506472942, 1e-9));  // NumPy reference
        CHECK(allclose(matmul(matmul(sv.U, diag(sv.s)), sv.Vt), B, 1e-10, 1e-10));
        CHECK(linalg::matrix_rank(B) == 3);
        CHECK(near(linalg::cond(B), 78.13922326120249, 1e-6));
        auto eh = linalg::eigh(array2d<double>({{2, 1}, {1, 2}}));
        CHECK(near(eh.values(0), 1.0) && near(eh.values(1), 3.0));
        auto eg = linalg::eig(array2d<double>({{0, -1}, {1, 0}}));
        CHECK(near(std::fabs(eg.values(0).imag()), 1.0));
        auto ls = linalg::lstsq(array2d<double>({{1, 0}, {0, 1}, {1, 1}}),
                                array1d<double>({0, 1, 2}));
        CHECK(near(ls.x(0), 1.0 / 3) && near(ls.x(1), 4.0 / 3));
        auto batch = arange<double>(0, 24).reshape({2, 3, 4});
        auto bm = matmul(batch, batch.transpose({0, 2, 1}));
        CHECK(bm.shape(0) == 2 && bm.shape(1) == 3 && near(bm(1, 2, 2), 1854));
        CHECK(argsort(B, 0)(3, 0) == 2);
        auto r = roots(array1d<double>({1, -3, 2}));
        CHECK(near(r(0).real() + r(1).real(), 3.0));
        auto fit = polyfit(arange<double>(0, 5),
                           arange<double>(0, 5) * arange<double>(0, 5) * 2.0 + 1.0, 2);
        CHECK(near(fit(0), 2.0, 1e-9) && near(fit(2), 1.0, 1e-9));
        CHECK(near(einsum("ij,jk->ik", {A, A})(0, 0), 20.0));
        CHECK(near(einsum("ii->", {A}).flat(0), 7.0));
        CHECK(near(kron(A, A)(3, 3), 9.0));
        CHECK(near(nansum(array1d<double>(
                      {1, std::numeric_limits<double>::quiet_NaN(), 2})), 3.0));
        auto sd = linalg::slogdet(A);
        CHECK(sd.first == 1 && near(std::exp(sd.second), 8.0));
        Generator gen2(7);
        auto mvn = multivariate_normal(gen2, array1d<double>({0, 0}),
                                       array2d<double>({{1, 0}, {0, 1}}), 4);
        CHECK(mvn.shape(0) == 4 && mvn.shape(1) == 2);
    }

    // Printing doesn't crash and truncates long axes
    std::string s = to_string(arange<double>(0, 100));
    CHECK(s.find("...") != std::string::npos);
    std::cout << a << "\n";

    std::printf("%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
