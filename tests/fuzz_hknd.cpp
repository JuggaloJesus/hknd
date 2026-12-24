// Differential fuzz generator: writes random cases (inputs + HKND output
// as .npy + manifest) for tests/fuzz_compare.py to check against NumPy.
// Usage: fuzz_hknd <outdir> [num_cases] [seed]
#include <hknd/hknd.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>

using namespace hknd;
namespace fs = std::filesystem;

static std::mt19937_64 rng;
static std::string dir;
static std::ofstream manifest;
static int case_id = 0;

static int randint(int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}
static ndarray<double> rand_array(Shape shape, double scale = 2.0) {
    auto a = ndarray<double>::uninitialized(shape);
    std::normal_distribution<double> d(0, scale);
    auto f = a.ravel();
    for (int64_t i = 0; i < f.size(); ++i) f(i) = d(rng);
    return a;
}
static Shape rand_shape(int max_ndim = 3, int max_dim = 6) {
    int nd = randint(1, max_ndim);
    Shape s;
    for (int i = 0; i < nd; ++i) s.push_back(randint(1, max_dim));
    return s;
}
template <typename T>
static void save_in(int idx, const ndarray<T>& a) {
    save_npy(dir + "/case" + std::to_string(case_id) + "_in" +
                 std::to_string(idx) + ".npy",
             a);
}
template <typename T>
static void emit(const std::string& op, const ndarray<T>& out,
                 const std::string& params = "") {
    save_npy(dir + "/case" + std::to_string(case_id) + "_out.npy", out);
    manifest << case_id << " " << op << " " << params << "\n";
    ++case_id;
}

int main(int argc, char** argv) {
    dir = argc > 1 ? argv[1] : "fuzz_cases";
    int num = argc > 2 ? std::atoi(argv[2]) : 600;
    uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 12345;
    rng.seed(seed);
    fs::create_directories(dir);
    manifest.open(dir + "/manifest.txt");

    for (int c = 0; c < num; ++c) {
        int op = randint(0, 23);
        try {
            switch (op) {
                case 0: case 1: case 2: {  // broadcast elementwise
                    Shape base = rand_shape();
                    Shape other = base;
                    for (auto& d : other)
                        if (randint(0, 1)) d = 1;
                    if (randint(0, 1) && other.size() > 1)
                        other.erase(other.begin());
                    auto a = rand_array(base), b = rand_array(other);
                    save_in(0, a); save_in(1, b);
                    if (op == 0) emit("add", a + b);
                    else if (op == 1) emit("mul", a * b);
                    else emit("sub", a - b);
                    break;
                }
                case 3: {  // axis sum/mean
                    auto a = rand_array(rand_shape());
                    int64_t ax = randint(0, (int)a.ndim() - 1);
                    save_in(0, a);
                    emit("sum_axis", a.sum(ax), std::to_string(ax));
                    break;
                }
                case 4: {
                    auto a = rand_array(rand_shape());
                    int64_t ax = randint(0, (int)a.ndim() - 1);
                    save_in(0, a);
                    emit("mean_axis", a.mean(ax), std::to_string(ax));
                    break;
                }
                case 5: {  // transpose + elementwise (strided)
                    int64_t m = randint(1, 8), n = randint(1, 8);
                    auto a = rand_array({m, n}), b = rand_array({n, m});
                    save_in(0, a); save_in(1, b);
                    emit("transpose_add", a + b.T());
                    break;
                }
                case 6: {  // slice
                    auto a = rand_array({randint(2, 9), randint(2, 9)});
                    int64_t start = randint(0, (int)a.shape(0) - 1);
                    int64_t step = randint(1, 3);
                    save_in(0, a);
                    emit("slice_rows",
                         a.slice(0, start, a.shape(0), step).copy(),
                         std::to_string(start) + " " + std::to_string(step));
                    break;
                }
                case 7: {  // matmul / batched
                    if (randint(0, 1)) {
                        int64_t m = randint(1, 7), k = randint(1, 7),
                                n = randint(1, 7);
                        auto a = rand_array({m, k}), b = rand_array({k, n});
                        save_in(0, a); save_in(1, b);
                        emit("matmul", matmul(a, b));
                    } else {
                        int64_t batch = randint(1, 4), m = randint(1, 5),
                                k = randint(1, 5), n = randint(1, 5);
                        auto a = rand_array({batch, m, k});
                        auto b = rand_array({k, n});
                        save_in(0, a); save_in(1, b);
                        emit("matmul", matmul(a, b));
                    }
                    break;
                }
                case 8: {  // fft any length
                    int64_t n = randint(1, 130);
                    auto a = rand_array({n});
                    save_in(0, a);
                    emit("fft", fft::fft(a));
                    break;
                }
                case 9: {
                    int64_t n = randint(1, 130);
                    auto a = rand_array({n});
                    save_in(0, a);
                    emit("rfft", fft::rfft(a));
                    break;
                }
                case 10: {  // fancy take
                    auto a = rand_array({randint(2, 9), randint(1, 6)});
                    int64_t cnt = randint(1, 8);
                    auto idx = ndarray<int64_t>::uninitialized({cnt});
                    for (int64_t i = 0; i < cnt; ++i)
                        idx(i) = randint(-(int)a.shape(0), (int)a.shape(0) - 1);
                    save_in(0, a); save_in(1, idx);
                    emit("take0", take(a, idx, 0));
                    break;
                }
                case 11: {  // boolean mask
                    auto a = rand_array(rand_shape(2, 7));
                    save_in(0, a);
                    emit("mask_gt0", a[a > 0.0]);
                    break;
                }
                case 12: {  // sort / argsort axis
                    auto a = rand_array({randint(1, 6), randint(1, 9)});
                    int64_t ax = randint(0, 1);
                    save_in(0, a);
                    if (randint(0, 1)) emit("sort_axis", sort(a, ax),
                                            std::to_string(ax));
                    else emit("argsort_axis", argsort(a, ax),
                              std::to_string(ax));
                    break;
                }
                case 13: {  // qr reconstruction handled in python via Q,R
                    auto a = rand_array({randint(2, 7), randint(2, 7)});
                    save_in(0, a);
                    auto qr = linalg::qr(a);
                    save_npy(dir + "/case" + std::to_string(case_id) +
                                 "_aux.npy", qr.R);
                    emit("qr_q", qr.Q);
                    break;
                }
                case 14: {  // svd singular values
                    auto a = rand_array({randint(1, 7), randint(1, 7)});
                    save_in(0, a);
                    emit("svd_s", linalg::svd(a).s);
                    break;
                }
                case 15: {  // eigh values
                    int64_t n = randint(1, 7);
                    auto a = rand_array({n, n});
                    a = a + a.T();
                    save_in(0, a);
                    emit("eigh_values", linalg::eigh(a).values);
                    break;
                }
                case 16: {  // solve
                    int64_t n = randint(1, 7);
                    auto a = rand_array({n, n}) + eye<double>(n) * n;
                    auto b = rand_array({n});
                    save_in(0, a); save_in(1, b);
                    emit("solve", linalg::solve(a, b));
                    break;
                }
                case 17: {  // convolve
                    auto a = rand_array({randint(1, 12)});
                    auto b = rand_array({randint(1, 8)});
                    save_in(0, a); save_in(1, b);
                    emit("convolve", convolve(a, b));
                    break;
                }
                case 18: {  // pad
                    auto a = rand_array({randint(1, 6), randint(1, 6)});
                    int64_t p0 = randint(0, 3), p1 = randint(0, 3);
                    int mode = randint(0, 3);
                    save_in(0, a);
                    PadMode pm = mode == 0 ? PadMode::Constant
                                 : mode == 1 ? PadMode::Edge
                                 : mode == 2 ? PadMode::Reflect
                                             : PadMode::Wrap;
                    emit("pad", pad(a, {{p0, p0}, {p1, p1}}, pm, 0.0),
                         std::to_string(p0) + " " + std::to_string(p1) +
                             " " + std::to_string(mode));
                    break;
                }
                case 19: {  // tile / repeat
                    auto a = rand_array({randint(1, 5), randint(1, 5)});
                    int64_t r = randint(1, 3);
                    save_in(0, a);
                    if (randint(0, 1))
                        emit("tile", tile(a, {r, r}), std::to_string(r));
                    else
                        emit("repeat1", repeat(a, r, 1), std::to_string(r));
                    break;
                }
                case 20: {  // percentile / median as 1-elem
                    auto a = rand_array(rand_shape(2, 9));
                    double q = randint(0, 100);
                    save_in(0, a);
                    emit("percentile",
                         array1d<double>({percentile(a, q)}),
                         std::to_string(q));
                    break;
                }
                case 21: {  // cumsum / diff
                    auto a = rand_array({randint(1, 6), randint(1, 9)});
                    int64_t ax = randint(0, 1);
                    save_in(0, a);
                    if (randint(0, 1))
                        emit("cumsum", cumsum(a, ax), std::to_string(ax));
                    else if (a.shape(ax) > 1)
                        emit("diff", diff(a, ax), std::to_string(ax));
                    else
                        emit("cumsum", cumsum(a, ax), std::to_string(ax));
                    break;
                }
                case 22: {  // ufuncs
                    auto a = rand_array(rand_shape());
                    save_in(0, a);
                    int which = randint(0, 2);
                    if (which == 0) emit("exp", exp(a));
                    else if (which == 1) emit("sin", sin(a));
                    else emit("sqrt_abs", sqrt(abs(a)));
                    break;
                }
                case 23: {  // eig values sorted by (real, imag) in python
                    int64_t n = randint(1, 6);
                    auto a = rand_array({n, n});
                    save_in(0, a);
                    emit("eig_values", linalg::eig(a).values);
                    break;
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "case %d op %d threw: %s\n", c, op, e.what());
        }
    }
    std::printf("generated %d cases in %s\n", case_id, dir.c_str());
    return 0;
}
