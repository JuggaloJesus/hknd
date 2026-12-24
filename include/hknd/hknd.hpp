// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hyper Kasual Ent.
// HKND 0.2.0 — Hyper Kasual NDArray
// A NumPy-style n-dimensional array library for C++17.
// Header-only, zero dependencies. One #include and go.
//
//   #include <hknd/hknd.hpp>
//   auto a = hknd::arange<double>(0, 12).reshape({3, 4});
//   auto b = a * 2.0 + 1.0;            // broadcasting, elementwise
//   auto c = hknd::matmul(a, a.T());   // matrix multiply
//   double s = b.sum();                // reductions
//   hknd::save_npy("b.npy", b);        // real .npy files, NumPy can read them
//
// Design notes (v0.1):
//  - ndarray<T> is a view over shared storage, like NumPy: slicing,
//    transpose and reshape (when possible) return views that alias the
//    original. copy() makes an independent, contiguous array.
//  - Elementwise ops broadcast following NumPy's rules.
//  - Contiguous same-shape operations take a raw-pointer fast path so the
//    compiler can auto-vectorize; strided/broadcast ops take a generic path.
//  - Comparisons return a Mask (ndarray<uint8_t>, 1 = true), because
//    std::vector<bool> is bit-packed and cannot hand out element references.
//  - v0.2 adds FFT (radix-2 + Bluestein, so any length works) with
//    complex<double> arrays, fancy indexing (a[index_array], a[mask],
//    take(), put(), add_at(), argwhere()), threading, and BLAS-accelerated
//    matmul.
//  - NOTHING IS OPTIONAL (Travis, 2026-12-23): every capability has a
//    built-in path that always functions. A system BLAS, if present, is
//    auto-detected at runtime and used as an accelerator — never a
//    requirement, never a compile flag. Threading falls back to serial
//    if threads cannot spawn. FFT works at every length.
//  - Not in v0.2: eig/SVD/QR, batched matmul, string/object dtypes,
//    GPU, threading. See README for the roadmap.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <condition_variable>
#include <mutex>
#include <thread>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <exception>
#include <type_traits>
#include <utility>
#include <vector>

#define HKND_VERSION "0.4.0"

#if defined(_MSC_VER)
#define HKND_RESTRICT __restrict
#else
#define HKND_RESTRICT __restrict__
#endif

namespace hknd {

inline const char* version() { return HKND_VERSION; }

using Shape = std::vector<int64_t>;
using Strides = std::vector<int64_t>;

// A slice range for one axis, NumPy-style: [start:stop:step].
// Leave start/stop empty for "from the beginning" / "to the end".
// Negative values count from the end, like NumPy.
struct Range {
    std::optional<int64_t> start;
    std::optional<int64_t> stop;
    int64_t step = 1;
    Range() = default;
    Range(int64_t start_, int64_t stop_, int64_t step_ = 1)
        : start(start_), stop(stop_), step(step_) {}
};
inline Range all() { return Range{}; }

namespace detail {

template <typename T>
struct is_complex : std::false_type {};
template <typename T>
struct is_complex<std::complex<T>> : std::true_type {};

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::invalid_argument("hknd: " + msg);
}

inline int64_t numel(const Shape& shape) {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) fail("negative dimension in shape");
        n *= d;
    }
    return shape.empty() ? 1 : n;
}

inline Strides contiguous_strides(const Shape& shape) {
    Strides s(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
        s[static_cast<size_t>(i)] =
            s[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    return s;
}

inline std::string shape_str(const Shape& shape) {
    std::ostringstream os;
    os << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) os << ", ";
        os << shape[i];
    }
    if (shape.size() == 1) os << ",";
    os << ")";
    return os.str();
}

// NumPy broadcasting rules. Throws if the shapes cannot broadcast.
inline Shape broadcast_shape(const Shape& a, const Shape& b) {
    size_t nd = std::max(a.size(), b.size());
    Shape out(nd, 1);
    for (size_t i = 0; i < nd; ++i) {
        int64_t da = i < nd - a.size() ? 1 : a[i - (nd - a.size())];
        int64_t db = i < nd - b.size() ? 1 : b[i - (nd - b.size())];
        if (da == db) out[i] = da;
        else if (da == 1) out[i] = db;
        else if (db == 1) out[i] = da;
        else fail("shapes " + shape_str(a) + " and " + shape_str(b) +
                  " cannot be broadcast together");
    }
    return out;
}

// Strides of `shape/strides` aligned to a broadcast result of rank nd,
// with stride 0 on broadcast (size-1 or missing) axes.
inline Strides broadcast_strides(const Shape& shape, const Strides& strides,
                                 size_t nd) {
    Strides out(nd, 0);
    size_t off = nd - shape.size();
    for (size_t i = 0; i < shape.size(); ++i)
        out[off + i] = shape[i] == 1 ? 0 : strides[i];
    return out;
}

inline int64_t normalize_axis(int64_t axis, size_t ndim, const char* what) {
    int64_t a = axis < 0 ? axis + static_cast<int64_t>(ndim) : axis;
    if (a < 0 || a >= static_cast<int64_t>(ndim))
        fail(std::string(what) + ": axis " + std::to_string(axis) +
             " out of range for " + std::to_string(ndim) + "-d array");
    return a;
}

inline int64_t normalize_index(int64_t idx, int64_t dim, const char* what) {
    int64_t i = idx < 0 ? idx + dim : idx;
    if (i < 0 || i >= dim)
        throw std::out_of_range(std::string("hknd: ") + what + " index " +
                                std::to_string(idx) + " out of bounds for axis "
                                "of size " + std::to_string(dim));
    return i;
}

}  // namespace detail




// ---- allocation cache -----------------------------------------------------
// Like NumPy's data cache: freed large blocks are kept for reuse instead of
// being returned to the OS, so repeated operations on big arrays do not pay
// fresh-page faults (mmap + kernel zeroing) on every allocation. On this
// machine that was ~130 ms of a 148 ms 16M-element add. Per-thread, exact
// size match, blocks >= 1 MiB only. Set the limit to 0 to disable (e.g. on
// memory-tight targets), or clear it to hand memory back to the OS.
namespace detail {
struct AllocCache {
    std::vector<std::pair<void*, std::size_t>> blocks;
    std::size_t total = 0;
    std::size_t limit = std::size_t{256} << 20;
    ~AllocCache() {
        for (auto& b : blocks) ::operator delete[](b.first);
    }
};
inline AllocCache& alloc_cache() {
    thread_local AllocCache cache;
    return cache;
}
inline void* cache_take(std::size_t bytes) {
    AllocCache& c = alloc_cache();
    for (size_t i = 0; i < c.blocks.size(); ++i) {
        if (c.blocks[i].second == bytes) {
            void* p = c.blocks[i].first;
            c.total -= bytes;
            c.blocks.erase(c.blocks.begin() + static_cast<int64_t>(i));
            return p;
        }
    }
    return nullptr;
}
inline bool cache_put(void* p, std::size_t bytes) {
    AllocCache& c = alloc_cache();
    if (bytes < (std::size_t{1} << 20) || c.total + bytes > c.limit)
        return false;
    c.blocks.emplace_back(p, bytes);
    c.total += bytes;
    return true;
}
}  // namespace detail

inline void set_allocation_cache_limit(std::size_t bytes) {
    detail::alloc_cache().limit = bytes;
}
inline void clear_allocation_cache() {
    detail::AllocCache& c = detail::alloc_cache();
    for (auto& b : c.blocks) ::operator delete[](b.first);
    c.blocks.clear();
    c.total = 0;
}
inline std::size_t allocation_cache_bytes() {
    return detail::alloc_cache().total;
}

// ---- threading ------------------------------------------------------------
// Zero-dependency std::thread parallelism for large operations
// (elementwise, sum, matmul rows, fancy gather, mask select, FFT lines).
// Small operations always run serially — thresholds are per operation —
// so per-frame game/sim calls are not taxed with thread spawns.
// set_num_threads(1) disables threading entirely.
namespace detail {
inline int& num_threads_ref() {
    static int n = [] {
        unsigned hc = std::thread::hardware_concurrency();
        if (hc == 0) hc = 1;
        if (hc > 32) hc = 32;
        return static_cast<int>(hc);
    }();
    return n;
}
// Persistent thread pool: workers are spawned once and reused, so
// medium operations don't pay thread-spawn costs. If spawning fails,
// chunks run serially on the caller — function never depends on
// threading succeeding. Nested parallel_for from a pool worker runs
// its chunks serially in that worker (no deadlock, no oversubscribe).
struct ThreadPool {
    std::mutex mutex;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::function<void(int)> task;
    int active = 0;
    int remaining = 0;
    uint64_t generation = 0;
    std::vector<std::thread> workers;

    void ensure_workers(int want) {
        std::lock_guard<std::mutex> lock(mutex);
        while (static_cast<int>(workers.size()) < want) {
            int index = static_cast<int>(workers.size()) + 1;
            try {
                workers.emplace_back([this, index] { worker_loop(index); });
            } catch (...) {
                break;  // fewer workers; caller covers the rest
            }
        }
    }
    void worker_loop(int index) {
        in_worker() = true;
        uint64_t seen = 0;
        while (true) {
            std::function<void(int)> local_task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv_start.wait(lock, [&] { return generation != seen; });
                seen = generation;
                if (index > active) continue;
                local_task = task;
            }
            local_task(index);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (--remaining == 0) cv_done.notify_one();
            }
        }
    }
    static bool& in_worker() {
        static thread_local bool flag = false;
        return flag;
    }
};
inline ThreadPool& thread_pool() {
    // Intentionally leaked: workers live for the process lifetime,
    // avoiding static-destruction-order hazards at exit.
    static ThreadPool* pool = new ThreadPool();
    return *pool;
}

// Calls func(begin, end, chunk_index) over [0, total) split across
// threads. Serial when total is below min_per_thread or threads == 1.
template <typename F>
void parallel_for(int64_t total, int64_t min_per_thread, F&& func) {
    int want = num_threads_ref();
    if (want <= 1 || total < min_per_thread || ThreadPool::in_worker()) {
        func(int64_t{0}, total, 0);
        return;
    }
    int64_t chunks = (total + min_per_thread - 1) / min_per_thread;
    int threads = static_cast<int>(std::min<int64_t>(want, chunks));
    if (threads <= 1) {
        func(int64_t{0}, total, 0);
        return;
    }
    int64_t chunk = (total + threads - 1) / threads;
    std::vector<std::exception_ptr> errors(static_cast<size_t>(threads));
    auto run_chunk = [&](int t) {
        int64_t begin = chunk * t;
        int64_t end = std::min(total, begin + chunk);
        if (begin >= end) return;
        try {
            func(begin, end, t);
        } catch (...) {
            errors[static_cast<size_t>(t)] = std::current_exception();
        }
    };
    ThreadPool& pool = thread_pool();
    pool.ensure_workers(threads - 1);
    int workers_available;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        workers_available =
            std::min(threads - 1, static_cast<int>(pool.workers.size()));
        pool.task = [&](int index) { run_chunk(index); };
        pool.active = workers_available;
        pool.remaining = workers_available;
        ++pool.generation;
    }
    pool.cv_start.notify_all();
    run_chunk(0);
    // Cover any chunks whose worker could not spawn.
    for (int t = workers_available + 1; t < threads; ++t) run_chunk(t);
    if (workers_available > 0) {
        std::unique_lock<std::mutex> lock(pool.mutex);
        pool.cv_done.wait(lock, [&] { return pool.remaining == 0; });
    }
    for (auto& e : errors)
        if (e) std::rethrow_exception(e);
}
}  // namespace detail

inline void set_num_threads(int n) {
    detail::num_threads_ref() = n < 1 ? 1 : n;
}
inline int get_num_threads() { return detail::num_threads_ref(); }

// ---- BLAS: auto-detected accelerator, never a requirement ----------------
// NOTHING IS OPTIONAL: matmul always functions via the built-in
// packed-panel kernel below. If a system BLAS (OpenBLAS, reference BLAS,
// MKL) is present at runtime, it is dlopen'd automatically and used for
// large float/double matmul — no compile flag, no linking, no setup.
// set_use_blas(false) forces the built-in kernel (benchmarks/debugging);
// the computation happens either way.
namespace detail {
inline bool& use_blas_ref() {
    static bool v = true;
    return v;
}
using dgemm_fn = void (*)(const char*, const char*, const int*, const int*,
                          const int*, const double*, const double*,
                          const int*, const double*, const int*,
                          const double*, double*, const int*);
using sgemm_fn = void (*)(const char*, const char*, const int*, const int*,
                          const int*, const float*, const float*, const int*,
                          const float*, const int*, const float*, float*,
                          const int*);
struct BlasFns {
    dgemm_fn dgemm = nullptr;
    sgemm_fn sgemm = nullptr;
};
inline const BlasFns& blas_fns() {
    static BlasFns fns = [] {
        BlasFns f;
#ifdef _WIN32
        extern "C" void* __stdcall LoadLibraryA(const char*);
        extern "C" void* __stdcall GetProcAddress(void*, const char*);
        const char* names[] = {"libopenblas.dll", "openblas.dll",
                               "mkl_rt.dll", "libblas.dll"};
        for (const char* name : names) {
            void* h = LoadLibraryA(name);
            if (!h) continue;
            f.dgemm = reinterpret_cast<dgemm_fn>(
                GetProcAddress(h, "dgemm_"));
            if (!f.dgemm)
                f.dgemm = reinterpret_cast<dgemm_fn>(
                    GetProcAddress(h, "dgemm"));
            f.sgemm = reinterpret_cast<sgemm_fn>(
                GetProcAddress(h, "sgemm_"));
            if (!f.sgemm)
                f.sgemm = reinterpret_cast<sgemm_fn>(
                    GetProcAddress(h, "sgemm"));
            if (f.dgemm && f.sgemm) break;
            f.dgemm = nullptr;
            f.sgemm = nullptr;
        }
#else
        const char* names[] = {"libopenblas.so.0", "libopenblas.so",
                               "libblas.so.3",    "libblas.so",
                               "libmkl_rt.so",    "libopenblas.dylib",
                               "libblas.dylib"};
        for (const char* name : names) {
            void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            f.dgemm = reinterpret_cast<dgemm_fn>(dlsym(h, "dgemm_"));
            if (!f.dgemm)
                f.dgemm = reinterpret_cast<dgemm_fn>(dlsym(h, "dgemm"));
            f.sgemm = reinterpret_cast<sgemm_fn>(dlsym(h, "sgemm_"));
            if (!f.sgemm)
                f.sgemm = reinterpret_cast<sgemm_fn>(dlsym(h, "sgemm"));
            if (f.dgemm && f.sgemm) break;
            f.dgemm = nullptr;
            f.sgemm = nullptr;
        }
#endif
        return f;
    }();
    return fns;
}
}  // namespace detail
inline void set_use_blas(bool v) { detail::use_blas_ref() = v; }
inline bool blas_available() {
    return detail::blas_fns().dgemm != nullptr;
}
inline bool use_blas() { return blas_available() && detail::use_blas_ref(); }

template <typename T>
class ndarray;
template <typename A, typename B, typename F>
auto elementwise(const ndarray<A>&, const ndarray<B>&, F)
    -> ndarray<decltype(std::declval<F>()(A{}, B{}))>;
template <typename A, typename F>
auto elementwise_unary(const ndarray<A>&, F)
    -> ndarray<decltype(std::declval<F>()(A{}))>;
template <typename A, typename S, typename F>
auto elementwise_scalar(const ndarray<A>&, S, F)
    -> ndarray<decltype(std::declval<F>()(A{}, S{}))>;
template <typename A>
ndarray<A> concatenate(const std::vector<ndarray<A>>&, int64_t);

template <typename Elem>
class ndarray {
    static_assert(!std::is_same<Elem, bool>::value,
                  "hknd: ndarray<bool> is not supported (vector<bool> is "
                  "bit-packed); use ndarray<uint8_t> masks instead");

public:
    using value_type = Elem;

private:
    static std::shared_ptr<Elem[]> make_storage(int64_t n) {
        std::size_t count = static_cast<std::size_t>(n);
        if constexpr (std::is_trivially_copyable<Elem>::value) {
            std::size_t bytes = count * sizeof(Elem);
            void* p = bytes >= (std::size_t{1} << 20)
                          ? detail::cache_take(bytes)
                          : nullptr;
            if (!p) p = ::operator new[](bytes == 0 ? 1 : bytes);
            return std::shared_ptr<Elem[]>(
                static_cast<Elem*>(p), [bytes](Elem* q) {
                    if (!detail::cache_put(q, bytes))
                        ::operator delete[](q);
                });
        } else {
            return std::shared_ptr<Elem[]>(new Elem[count]);
        }
    }

public:

    // ---- construction -----------------------------------------------------
    ndarray() : buf_(make_storage(0)), shape_{0} {}

    // Zero-initialized, like np.zeros. (Use uninitialized() for np.empty.)
    explicit ndarray(Shape shape) : shape_(std::move(shape)) {
        strides_ = detail::contiguous_strides(shape_);
        int64_t n = detail::numel(shape_);
        buf_ = make_storage(n);
        std::fill(buf_.get(), buf_.get() + n, Elem{});
    }

    // Uninitialized storage, like np.empty. Every element must be written
    // before it is read. Internal operations use this for their outputs.
    static ndarray uninitialized(Shape shape) {
        ndarray a;
        a.shape_ = std::move(shape);
        a.strides_ = detail::contiguous_strides(a.shape_);
        a.buf_ = make_storage(detail::numel(a.shape_));
        return a;
    }

    ndarray(Shape shape, Elem fill_value) : shape_(std::move(shape)) {
        strides_ = detail::contiguous_strides(shape_);
        int64_t n = detail::numel(shape_);
        buf_ = make_storage(n);
        std::fill(buf_.get(), buf_.get() + n, fill_value);
    }

    ndarray(Shape shape, std::vector<Elem> data) : shape_(std::move(shape)) {
        if (static_cast<int64_t>(data.size()) != detail::numel(shape_))
            detail::fail("data size " + std::to_string(data.size()) +
                         " does not match shape " +
                         detail::shape_str(shape_));
        strides_ = detail::contiguous_strides(shape_);
        buf_ = make_storage(static_cast<int64_t>(data.size()));
        std::copy(data.begin(), data.end(), buf_.get());
    }

    // 1-d from an initializer list: ndarray<double> a = {1, 2, 3};
    ndarray(std::initializer_list<Elem> values)
        : shape_{static_cast<int64_t>(values.size())} {
        strides_ = {1};
        buf_ = make_storage(static_cast<int64_t>(values.size()));
        std::copy(values.begin(), values.end(), buf_.get());
    }

    // ---- shape / metadata -------------------------------------------------
    size_t ndim() const { return shape_.size(); }
    const Shape& shape() const { return shape_; }
    const Strides& strides() const { return strides_; }
    int64_t size() const { return detail::numel(shape_); }
    bool empty() const { return size() == 0; }
    int64_t shape(int64_t axis) const {
        return shape_[static_cast<size_t>(
            detail::normalize_axis(axis, ndim(), "shape"))];
    }

    bool is_contiguous() const {
        int64_t expected = 1;
        for (int64_t ax = static_cast<int64_t>(ndim()) - 1; ax >= 0; --ax) {
            size_t u = static_cast<size_t>(ax);
            if (shape_[u] == 1) continue;
            if (strides_[u] != expected) return false;
            expected *= shape_[u];
        }
        return true;
    }
    // True if this array shares storage with `other` (i.e. is a view of it).
    bool shares_storage_with(const ndarray& other) const {
        return buf_ == other.buf_;
    }

    // Pointer to the first logical element. Only walk it directly when
    // is_contiguous() is true.
    Elem* data() { return buf_.get() + offset_; }
    const Elem* data() const { return buf_.get() + offset_; }

    // ---- element access ---------------------------------------------------
    int64_t offset_of(const std::vector<int64_t>& idx) const {
        if (idx.size() != ndim())
            detail::fail("expected " + std::to_string(ndim()) +
                         " indices, got " + std::to_string(idx.size()));
        int64_t off = offset_;
        for (size_t i = 0; i < idx.size(); ++i)
            off += detail::normalize_index(idx[i], shape_[i], "element") *
                   strides_[i];
        return off;
    }
    Elem& operator()(const std::vector<int64_t>& idx) {
        return buf_[static_cast<size_t>(offset_of(idx))];
    }
    const Elem& operator()(const std::vector<int64_t>& idx) const {
        return buf_[static_cast<size_t>(offset_of(idx))];
    }
    template <typename... Idx,
              typename = std::enable_if_t<
                  (std::is_integral<Idx>::value && ...)>>
    Elem& operator()(Idx... idx) {
        return (*this)(std::vector<int64_t>{static_cast<int64_t>(idx)...});
    }
    template <typename... Idx,
              typename = std::enable_if_t<
                  (std::is_integral<Idx>::value && ...)>>
    const Elem& operator()(Idx... idx) const {
        return (*this)(std::vector<int64_t>{static_cast<int64_t>(idx)...});
    }

    // Flat logical-order access (C order), bounds-checked.
    Elem& flat(int64_t pos) {
        return buf_[static_cast<size_t>(flat_offset(pos))];
    }
    const Elem& flat(int64_t pos) const {
        return buf_[static_cast<size_t>(flat_offset(pos))];
    }

    // View of one index along axis 0 (a row, for a 2-d array). Aliases.
    ndarray operator[](int64_t i) const { return select(0, i); }
    // Fancy indexing a[index_array]: gathers rows along axis 0.
    // Returns a copy, like NumPy. Defined after take().
    ndarray operator[](const ndarray<int64_t>& indices) const;
    // Boolean mask indexing a[mask]: copy of selected rows/elements.
    ndarray operator[](const ndarray<uint8_t>& mask) const;

    // View with `axis` fixed at `index` (axis is dropped). Aliases.
    ndarray select(int64_t axis, int64_t index) const {
        int64_t ax = detail::normalize_axis(axis, ndim(), "select");
        int64_t ix = detail::normalize_index(
            index, shape_[static_cast<size_t>(ax)], "select");
        ndarray v = *this;
        v.offset_ += ix * strides_[static_cast<size_t>(ax)];
        v.shape_.erase(v.shape_.begin() + ax);
        v.strides_.erase(v.strides_.begin() + ax);
        return v;
    }

    // NumPy-style slice of one axis. Aliases the original.
    ndarray slice(int64_t axis, Range r) const {
        int64_t ax = detail::normalize_axis(axis, ndim(), "slice");
        int64_t dim = shape_[static_cast<size_t>(ax)];
        if (r.step == 0) detail::fail("slice step cannot be zero");
        int64_t start, stop;
        if (r.step > 0) {
            start = r.start ? clamp_slice(*r.start, dim, 0, dim) : 0;
            stop = r.stop ? clamp_slice(*r.stop, dim, 0, dim) : dim;
        } else {
            start = r.start ? clamp_slice(*r.start, dim, -1, dim - 1)
                            : dim - 1;
            stop = r.stop ? clamp_slice(*r.stop, dim, -1, dim - 1) : -1;
        }
        int64_t len = 0;
        if (r.step > 0 && stop > start)
            len = (stop - start + r.step - 1) / r.step;
        if (r.step < 0 && start > stop)
            len = (start - stop - r.step - 1) / (-r.step);
        ndarray v = *this;
        v.offset_ += start * strides_[static_cast<size_t>(ax)];
        v.shape_[static_cast<size_t>(ax)] = len;
        v.strides_[static_cast<size_t>(ax)] *= r.step;
        return v;
    }
    ndarray slice(int64_t axis, int64_t start, int64_t stop,
                  int64_t step = 1) const {
        return slice(axis, Range(start, stop, step));
    }

    // ---- views / copies ---------------------------------------------------
    // Reshape; one dimension may be -1 (inferred). View if contiguous,
    // otherwise a copy is reshaped (NumPy does the same).
    ndarray reshape(Shape new_shape) const {
        int64_t infer_at = -1;
        int64_t known = 1;
        for (size_t i = 0; i < new_shape.size(); ++i) {
            if (new_shape[i] == -1) {
                if (infer_at >= 0)
                    detail::fail("reshape: at most one dimension may be -1");
                infer_at = static_cast<int64_t>(i);
            } else if (new_shape[i] < 0) {
                detail::fail("reshape: negative dimension");
            } else {
                known *= new_shape[i];
            }
        }
        if (infer_at >= 0) {
            if (known == 0 || size() % known != 0)
                detail::fail("reshape: cannot infer dimension for size " +
                             std::to_string(size()));
            new_shape[static_cast<size_t>(infer_at)] = size() / known;
        }
        if (detail::numel(new_shape) != size())
            detail::fail("reshape: cannot reshape size " +
                         std::to_string(size()) + " into " +
                         detail::shape_str(new_shape));
        if (!is_contiguous()) return copy().reshape(new_shape);
        ndarray v = *this;
        v.shape_ = new_shape;
        v.strides_ = detail::contiguous_strides(new_shape);
        return v;
    }
    ndarray ravel() const { return reshape({size()}); }
    ndarray flatten() const { return copy().reshape({size()}); }

    ndarray transpose() const {
        ndarray v = *this;
        std::reverse(v.shape_.begin(), v.shape_.end());
        std::reverse(v.strides_.begin(), v.strides_.end());
        return v;
    }
    ndarray transpose(std::vector<int64_t> perm) const {
        if (perm.size() != ndim())
            detail::fail("transpose: permutation length must equal ndim");
        ndarray v = *this;
        Shape ns(ndim());
        Strides nt(ndim());
        std::vector<bool> seen(ndim(), false);
        for (size_t i = 0; i < perm.size(); ++i) {
            int64_t ax = detail::normalize_axis(perm[i], ndim(), "transpose");
            if (seen[static_cast<size_t>(ax)])
                detail::fail("transpose: repeated axis in permutation");
            seen[static_cast<size_t>(ax)] = true;
            ns[i] = shape_[static_cast<size_t>(ax)];
            nt[i] = strides_[static_cast<size_t>(ax)];
        }
        v.shape_ = ns;
        v.strides_ = nt;
        return v;
    }
    ndarray T() const { return transpose(); }

    // Independent contiguous copy in logical (C) order.
    ndarray copy() const {
        ndarray out = ndarray::uninitialized(shape_);
        if (is_contiguous()) {
            std::copy(data(), data() + size(), out.data());
        } else {
            for (int64_t i = 0; i < size(); ++i) out.flat(i) = flat(i);
        }
        return out;
    }

    template <typename U>
    ndarray<U> astype() const {
        auto out = ndarray<U>::uninitialized(shape_);
        for (int64_t i = 0; i < size(); ++i)
            out.flat(i) = static_cast<U>(flat(i));
        return out;
    }

    std::vector<Elem> to_vector() const {
        std::vector<Elem> out;
        out.reserve(static_cast<size_t>(size()));
        if (is_contiguous()) {
            out.assign(data(), data() + size());
        } else {
            for (int64_t i = 0; i < size(); ++i) out.push_back(flat(i));
        }
        return out;
    }

    void fill(Elem value) {
        if (is_contiguous()) {
            std::fill(data(), data() + size(), value);
        } else {
            for (int64_t i = 0; i < size(); ++i) flat(i) = value;
        }
    }

    // Broadcast-assign into this array in place (NumPy's a[...] = b).
    ndarray& assign(const ndarray& other);
    ndarray& assign(Elem scalar) {
        fill(scalar);
        return *this;
    }

    // ---- reductions -------------------------------------------------------
    using accum_t = std::conditional_t<
        std::is_floating_point<Elem>::value ||
            detail::is_complex<Elem>::value,
        Elem, int64_t>;
    using mean_t =
        std::conditional_t<detail::is_complex<Elem>::value, Elem, double>;

    accum_t sum() const {
        accum_t acc = 0;
        if (is_contiguous()) {
            const Elem* HKND_RESTRICT p = data();
            int64_t n = size();
            // Per-chunk partials; summation order depends on thread count
            // (like any parallel reduction). set_num_threads(1) for the
            // fixed serial order.
            std::vector<accum_t> partials(
                static_cast<size_t>(detail::num_threads_ref()), accum_t{});
            detail::parallel_for(
                n, int64_t{1} << 20,
                [&](int64_t begin, int64_t end, int slot) {
                    accum_t accs[8] = {};
                    int64_t i = begin;
                    for (; i + 8 <= end; i += 8)
                        for (int k = 0; k < 8; ++k) accs[k] += p[i + k];
                    accum_t part = 0;
                    for (int k = 0; k < 8; ++k) part += accs[k];
                    for (; i < end; ++i) part += p[i];
                    partials[static_cast<size_t>(slot)] = part;
                });
            for (accum_t v : partials) acc += v;
        } else {
            for (int64_t i = 0; i < size(); ++i) acc += flat(i);
        }
        return acc;
    }
    mean_t mean() const {
        if (empty()) detail::fail("mean of empty array");
        return static_cast<mean_t>(sum()) /
               static_cast<double>(size());
    }
    Elem min() const { return extreme(true); }
    Elem max() const { return extreme(false); }
    double var(int64_t ddof = 0) const {
        if (size() - ddof <= 0) detail::fail("var: not enough elements");
        mean_t m = mean();
        double acc = 0;
        for (int64_t i = 0; i < size(); ++i) {
            if constexpr (detail::is_complex<Elem>::value) {
                acc += std::norm(flat(i) - m);
            } else {
                double d = static_cast<double>(flat(i)) - m;
                acc += d * d;
            }
        }
        return acc / static_cast<double>(size() - ddof);
    }
    double std(int64_t ddof = 0) const { return std::sqrt(var(ddof)); }
    int64_t argmin() const { return arg_extreme(true); }
    int64_t argmax() const { return arg_extreme(false); }
    int64_t count_nonzero() const {
        if (is_contiguous()) {
            const Elem* HKND_RESTRICT p = data();
            int64_t total = size();
            std::vector<int64_t> partials(
                static_cast<size_t>(detail::num_threads_ref()), 0);
            detail::parallel_for(
                total, int64_t{1} << 20,
                [&](int64_t begin, int64_t end, int slot) {
                    int64_t n = 0;
                    for (int64_t i = begin; i < end; ++i)
                        n += p[i] != Elem{} ? 1 : 0;
                    partials[static_cast<size_t>(slot)] = n;
                });
            int64_t n = 0;
            for (int64_t v : partials) n += v;
            return n;
        }
        int64_t n = 0;
        for (int64_t i = 0; i < size(); ++i) n += flat(i) != Elem{} ? 1 : 0;
        return n;
    }
    bool any() const { return count_nonzero() > 0; }
    bool all() const { return count_nonzero() == size(); }

    // Axis reductions. keepdims keeps the reduced axis as size 1.
    ndarray<accum_t> sum(int64_t axis, bool keepdims = false) const;
    ndarray<mean_t> mean(int64_t axis, bool keepdims = false) const;
    ndarray<Elem> min(int64_t axis, bool keepdims = false) const;
    ndarray<Elem> max(int64_t axis, bool keepdims = false) const;
    ndarray<double> std_axis(int64_t axis, bool keepdims = false) const;
    // (axis std is std_axis because std(ddof) is the scalar form)

    // ---- iteration (logical order) ----------------------------------------
    struct iterator {
        const ndarray* a = nullptr;
        int64_t pos = 0;
        Elem& operator*() const {
            return const_cast<ndarray*>(a)->flat(pos);
        }
        iterator& operator++() { ++pos; return *this; }
        bool operator!=(const iterator& o) const { return pos != o.pos; }
        bool operator==(const iterator& o) const { return pos == o.pos; }
    };
    iterator begin() const { return iterator{this, 0}; }
    iterator end() const { return iterator{this, size()}; }

private:
    std::shared_ptr<Elem[]> buf_;
    int64_t offset_ = 0;
    Shape shape_;
    Strides strides_;

    static int64_t clamp_slice(int64_t v, int64_t dim, int64_t lo,
                               int64_t hi) {
        if (v < 0) v += dim;
        return std::max(lo, std::min(hi, v));
    }

    int64_t flat_offset(int64_t pos) const {
        int64_t n = size();
        int64_t p = pos < 0 ? pos + n : pos;
        if (p < 0 || p >= n)
            throw std::out_of_range("hknd: flat index " +
                                    std::to_string(pos) +
                                    " out of bounds for size " +
                                    std::to_string(n));
        if (is_contiguous()) return offset_ + p;
        int64_t off = offset_;
        for (int64_t ax = static_cast<int64_t>(ndim()) - 1; ax >= 0; --ax) {
            int64_t dim = shape_[static_cast<size_t>(ax)];
            int64_t idx = dim == 0 ? 0 : p % dim;
            p = dim == 0 ? 0 : p / dim;
            off += idx * strides_[static_cast<size_t>(ax)];
        }
        return off;
    }

    Elem extreme(bool want_min) const {
        if (empty()) detail::fail("min/max of empty array");
        Elem best = flat(0);
        for (int64_t i = 1; i < size(); ++i) {
            Elem v = flat(i);
            if (want_min ? v < best : v > best) best = v;
        }
        return best;
    }
    int64_t arg_extreme(bool want_min) const {
        if (empty()) detail::fail("argmin/argmax of empty array");
        int64_t best_i = 0;
        Elem best = flat(0);
        for (int64_t i = 1; i < size(); ++i) {
            Elem v = flat(i);
            if (want_min ? v < best : v > best) { best = v; best_i = i; }
        }
        return best_i;
    }

    template <typename U>
    friend class ndarray;
    // Internal view constructor used by friends (broadcast ops, I/O).
    struct view_tag {};
    ndarray(view_tag, std::shared_ptr<Elem[]> buf, int64_t offset,
            Shape shape, Strides strides)
        : buf_(std::move(buf)),
          offset_(offset),
          shape_(std::move(shape)),
          strides_(std::move(strides)) {}

    template <typename A, typename B, typename F>
    friend auto elementwise(const ndarray<A>&, const ndarray<B>&, F)
        -> ndarray<decltype(std::declval<F>()(A{}, B{}))>;
    template <typename A, typename F>
    friend auto elementwise_unary(const ndarray<A>&, F)
        -> ndarray<decltype(std::declval<F>()(A{}))>;
    template <typename A, typename S, typename F>
    friend auto elementwise_scalar(const ndarray<A>&, S, F)
        -> ndarray<decltype(std::declval<F>()(A{}, S{}))>;
    template <typename A>
    friend ndarray<A> concatenate(const std::vector<ndarray<A>>&, int64_t);
};

using Mask = ndarray<uint8_t>;

// ---- elementwise engine ---------------------------------------------------
// Binary op with NumPy broadcasting. Same-shape contiguous inputs take a
// raw-pointer loop the compiler can auto-vectorize.
template <typename A, typename B, typename F>
auto elementwise(const ndarray<A>& a, const ndarray<B>& b, F f)
    -> ndarray<decltype(std::declval<F>()(A{}, B{}))> {
    using R = decltype(f(A{}, B{}));
    Shape out_shape = detail::broadcast_shape(a.shape(), b.shape());
    auto out = ndarray<R>::uninitialized(out_shape);
    if (a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous()) {
        const A* HKND_RESTRICT pa = a.data();
        const B* HKND_RESTRICT pb = b.data();
        R* HKND_RESTRICT po = out.data();
        int64_t n = out.size();
        detail::parallel_for(n, int64_t{1} << 18,
                             [&](int64_t begin, int64_t end, int) {
                                 for (int64_t i = begin; i < end; ++i)
                                     po[i] = f(pa[i], pb[i]);
                             });
        return out;
    }
    size_t nd = out_shape.size();
    Strides sa = detail::broadcast_strides(a.shape(), a.strides(), nd);
    Strides sb = detail::broadcast_strides(b.shape(), b.strides(), nd);
    if (nd >= 1 && (sa.back() == 1 || sa.back() == 0) &&
        (sb.back() == 1 || sb.back() == 0)) {
        // Inner loop over the last axis is a raw pointer walk (or a
        // broadcast scalar); odometer only over the outer axes.
        int64_t last = out_shape.back();
        int64_t outer = last == 0 ? 0 : out.size() / last;
        R* HKND_RESTRICT po = out.data();
        int64_t rows_per_thread =
            std::max<int64_t>(1, (int64_t{1} << 18) / std::max<int64_t>(last, 1));
        detail::parallel_for(
            outer, rows_per_thread,
            [&](int64_t row_begin, int64_t row_end, int) {
        std::vector<int64_t> idx(nd - 1, 0);
        int64_t off_a = a.offset_, off_b = b.offset_;
        // Advance odometer to row_begin.
        {
            int64_t p = row_begin;
            for (int64_t ax = static_cast<int64_t>(nd) - 2; ax >= 0; --ax) {
                size_t u = static_cast<size_t>(ax);
                idx[u] = out_shape[u] == 0 ? 0 : p % out_shape[u];
                p = out_shape[u] == 0 ? 0 : p / out_shape[u];
                off_a += idx[u] * sa[u];
                off_b += idx[u] * sb[u];
            }
        }
        for (int64_t row = row_begin; row < row_end; ++row) {
            const A* HKND_RESTRICT pa =
                &a.buf_[static_cast<size_t>(off_a)];
            const B* HKND_RESTRICT pb =
                &b.buf_[static_cast<size_t>(off_b)];
            R* HKND_RESTRICT prow = po + row * last;
            if (sa.back() == 1 && sb.back() == 1) {
                for (int64_t j = 0; j < last; ++j) prow[j] = f(pa[j], pb[j]);
            } else if (sa.back() == 1) {
                B bv = pb[0];
                for (int64_t j = 0; j < last; ++j) prow[j] = f(pa[j], bv);
            } else if (sb.back() == 1) {
                A av = pa[0];
                for (int64_t j = 0; j < last; ++j) prow[j] = f(av, pb[j]);
            } else {
                R v = f(pa[0], pb[0]);
                for (int64_t j = 0; j < last; ++j) prow[j] = v;
            }
            for (int64_t ax = static_cast<int64_t>(nd) - 2; ax >= 0; --ax) {
                size_t u = static_cast<size_t>(ax);
                if (++idx[u] < out_shape[u]) {
                    off_a += sa[u];
                    off_b += sb[u];
                    break;
                }
                idx[u] = 0;
                off_a -= sa[u] * (out_shape[u] - 1);
                off_b -= sb[u] * (out_shape[u] - 1);
            }
        }
            });
        return out;
    }
    std::vector<int64_t> idx(nd, 0);
    int64_t off_a = a.offset_, off_b = b.offset_;
    int64_t n = out.size();
    R* po = out.data();
    for (int64_t pos = 0; pos < n; ++pos) {
        po[pos] = f(a.buf_[static_cast<size_t>(off_a)],
                    b.buf_[static_cast<size_t>(off_b)]);
        for (int64_t ax = static_cast<int64_t>(nd) - 1; ax >= 0; --ax) {
            size_t u = static_cast<size_t>(ax);
            if (++idx[u] < out_shape[u]) {
                off_a += sa[u];
                off_b += sb[u];
                break;
            }
            idx[u] = 0;
            off_a -= sa[u] * (out_shape[u] - 1);
            off_b -= sb[u] * (out_shape[u] - 1);
        }
    }
    return out;
}

template <typename A, typename F>
auto elementwise_unary(const ndarray<A>& a, F f)
    -> ndarray<decltype(std::declval<F>()(A{}))> {
    using R = decltype(f(A{}));
    auto out = ndarray<R>::uninitialized(a.shape());
    if (a.is_contiguous()) {
        const A* HKND_RESTRICT pa = a.data();
        R* HKND_RESTRICT po = out.data();
        int64_t n = out.size();
        detail::parallel_for(n, int64_t{1} << 18,
                             [&](int64_t begin, int64_t end, int) {
                                 for (int64_t i = begin; i < end; ++i)
                                     po[i] = f(pa[i]);
                             });
    } else {
        for (int64_t i = 0; i < a.size(); ++i) out.flat(i) = f(a.flat(i));
    }
    return out;
}

template <typename A, typename S, typename F>
auto elementwise_scalar(const ndarray<A>& a, S s, F f)
    -> ndarray<decltype(std::declval<F>()(A{}, S{}))> {
    using R = decltype(f(A{}, S{}));
    auto out = ndarray<R>::uninitialized(a.shape());
    if (a.is_contiguous()) {
        const A* HKND_RESTRICT pa = a.data();
        R* HKND_RESTRICT po = out.data();
        int64_t n = out.size();
        detail::parallel_for(n, int64_t{1} << 18,
                             [&](int64_t begin, int64_t end, int) {
                                 for (int64_t i = begin; i < end; ++i)
                                     po[i] = f(pa[i], s);
                             });
    } else {
        for (int64_t i = 0; i < a.size(); ++i) out.flat(i) = f(a.flat(i), s);
    }
    return out;
}

template <typename Elem>
ndarray<Elem>& ndarray<Elem>::assign(const ndarray<Elem>& other) {
    Shape bs = detail::broadcast_shape(shape_, other.shape_);
    if (bs != shape_)
        detail::fail("assign: cannot broadcast " +
                     detail::shape_str(other.shape_) + " into " +
                     detail::shape_str(shape_));
    if (other.shape_ == shape_ && is_contiguous() && other.is_contiguous()) {
        std::copy(other.data(), other.data() + size(), data());
        return *this;
    }
    // Snapshot if the source aliases this array through a different view.
    ndarray src = shares_storage_with(other) ? other.copy() : other;
    Strides ss = detail::broadcast_strides(src.shape_, src.strides_, ndim());
    std::vector<int64_t> idx(ndim(), 0);
    int64_t off_s = src.offset_;
    for (int64_t pos = 0; pos < size(); ++pos) {
        flat(pos) = src.buf_[static_cast<size_t>(off_s)];
        for (int64_t ax = static_cast<int64_t>(ndim()) - 1; ax >= 0; --ax) {
            size_t u = static_cast<size_t>(ax);
            if (++idx[u] < shape_[u]) { off_s += ss[u]; break; }
            idx[u] = 0;
            off_s -= ss[u] * (shape_[u] - 1);
        }
    }
    return *this;
}

// ---- arithmetic operators -------------------------------------------------
#define HKND_BINARY_OP(OP)                                                    \
    template <typename A, typename B>                                         \
    auto operator OP(const ndarray<A>& a, const ndarray<B>& b) {              \
        return elementwise(a, b, [](A x, B y) { return x OP y; });            \
    }                                                                         \
    template <typename A, typename S,                                         \
              typename = std::enable_if_t<std::is_arithmetic<S>::value ||    \
                                detail::is_complex<S>::value>>        \
    auto operator OP(const ndarray<A>& a, S s) {                              \
        return elementwise_scalar(a, s, [](A x, S y) { return x OP y; });     \
    }                                                                         \
    template <typename S, typename B,                                         \
              typename = std::enable_if_t<std::is_arithmetic<S>::value ||    \
                                detail::is_complex<S>::value>>        \
    auto operator OP(S s, const ndarray<B>& b) {                              \
        return elementwise_scalar(b, s, [](B y, S x) { return x OP y; });     \
    }
HKND_BINARY_OP(+)
HKND_BINARY_OP(-)
HKND_BINARY_OP(*)
HKND_BINARY_OP(/)
#undef HKND_BINARY_OP

template <typename A>
auto operator-(const ndarray<A>& a) {
    return elementwise_unary(a, [](A x) { return -x; });
}
template <typename A>
auto operator+(const ndarray<A>& a) {
    return a.copy();
}

#define HKND_INPLACE_OP(OP, BINOP)                                            \
    template <typename A, typename B>                                         \
    ndarray<A>& operator OP(ndarray<A>& a, const ndarray<B>& b) {             \
        return a.assign((a BINOP b).template astype<A>());                    \
    }                                                                         \
    template <typename A, typename S,                                         \
              typename = std::enable_if_t<std::is_arithmetic<S>::value ||    \
                                detail::is_complex<S>::value>>        \
    ndarray<A>& operator OP(ndarray<A>& a, S s) {                             \
        return a.assign((a BINOP s).template astype<A>());                    \
    }
HKND_INPLACE_OP(+=, +)
HKND_INPLACE_OP(-=, -)
HKND_INPLACE_OP(*=, *)
HKND_INPLACE_OP(/=, /)
#undef HKND_INPLACE_OP

// Comparisons return a Mask (1 = true, 0 = false).
#define HKND_COMPARE_OP(OP)                                                   \
    template <typename A, typename B>                                         \
    Mask operator OP(const ndarray<A>& a, const ndarray<B>& b) {              \
        return elementwise(a, b, [](A x, B y) -> uint8_t {                    \
            return (x OP y) ? uint8_t{1} : uint8_t{0};                        \
        });                                                                   \
    }                                                                         \
    template <typename A, typename S,                                         \
              typename = std::enable_if_t<std::is_arithmetic<S>::value>>      \
    Mask operator OP(const ndarray<A>& a, S s) {                              \
        return elementwise_scalar(a, s, [](A x, S y) -> uint8_t {             \
            return (x OP y) ? uint8_t{1} : uint8_t{0};                        \
        });                                                                   \
    }
HKND_COMPARE_OP(==)
HKND_COMPARE_OP(!=)
HKND_COMPARE_OP(<)
HKND_COMPARE_OP(<=)
HKND_COMPARE_OP(>)
HKND_COMPARE_OP(>=)
#undef HKND_COMPARE_OP

inline Mask logical_and(const Mask& a, const Mask& b) {
    return elementwise(a, b, [](uint8_t x, uint8_t y) -> uint8_t {
        return (x && y) ? uint8_t{1} : uint8_t{0};
    });
}
inline Mask logical_or(const Mask& a, const Mask& b) {
    return elementwise(a, b, [](uint8_t x, uint8_t y) -> uint8_t {
        return (x || y) ? uint8_t{1} : uint8_t{0};
    });
}
inline Mask logical_not(const Mask& a) {
    return elementwise_unary(a, [](uint8_t x) -> uint8_t {
        return x ? uint8_t{0} : uint8_t{1};
    });
}

// ---- math ufuncs ----------------------------------------------------------
namespace detail {
template <typename T>
using float_promote_t =
    std::conditional_t<std::is_floating_point<T>::value, T, double>;
}  // namespace detail

#define HKND_UFUNC(NAME, EXPR)                                                \
    template <typename A>                                                     \
    auto NAME(const ndarray<A>& a) {                                          \
        using R = detail::float_promote_t<A>;                                 \
        return elementwise_unary(a, [](A x) -> R {                            \
            double v = static_cast<double>(x);                                \
            (void)v;                                                          \
            return static_cast<R>(EXPR);                                      \
        });                                                                   \
    }
HKND_UFUNC(sqrt, std::sqrt(v))
HKND_UFUNC(exp, std::exp(v))
HKND_UFUNC(log, std::log(v))
HKND_UFUNC(log2, std::log2(v))
HKND_UFUNC(log10, std::log10(v))
HKND_UFUNC(sin, std::sin(v))
HKND_UFUNC(cos, std::cos(v))
HKND_UFUNC(tan, std::tan(v))
HKND_UFUNC(asin, std::asin(v))
HKND_UFUNC(acos, std::acos(v))
HKND_UFUNC(atan, std::atan(v))
HKND_UFUNC(sinh, std::sinh(v))
HKND_UFUNC(cosh, std::cosh(v))
HKND_UFUNC(tanh, std::tanh(v))
HKND_UFUNC(floor, std::floor(v))
HKND_UFUNC(ceil, std::ceil(v))
HKND_UFUNC(round, std::round(v))
HKND_UFUNC(trunc, std::trunc(v))
#undef HKND_UFUNC

template <typename A>
auto abs(const ndarray<A>& a) {
    return elementwise_unary(a, [](A x) -> A {
        return x < A{} ? static_cast<A>(-x) : x;
    });
}
inline ndarray<double> abs(const ndarray<std::complex<double>>& a) {
    return elementwise_unary(
        a, [](std::complex<double> x) { return std::abs(x); });
}
inline ndarray<double> real(const ndarray<std::complex<double>>& a) {
    return elementwise_unary(
        a, [](std::complex<double> x) { return x.real(); });
}
inline ndarray<double> imag(const ndarray<std::complex<double>>& a) {
    return elementwise_unary(
        a, [](std::complex<double> x) { return x.imag(); });
}
inline ndarray<std::complex<double>> conj(
    const ndarray<std::complex<double>>& a) {
    return elementwise_unary(
        a, [](std::complex<double> x) { return std::conj(x); });
}
inline ndarray<double> angle(const ndarray<std::complex<double>>& a) {
    return elementwise_unary(
        a, [](std::complex<double> x) { return std::arg(x); });
}
#define HKND_UFUNC_COMPLEX(NAME)                                              \
    inline ndarray<std::complex<double>> NAME(                                \
        const ndarray<std::complex<double>>& a) {                             \
        return elementwise_unary(a, [](std::complex<double> x) {              \
            return std::NAME(x);                                              \
        });                                                                   \
    }
HKND_UFUNC_COMPLEX(sqrt)
HKND_UFUNC_COMPLEX(exp)
HKND_UFUNC_COMPLEX(log)
HKND_UFUNC_COMPLEX(sin)
HKND_UFUNC_COMPLEX(cos)
HKND_UFUNC_COMPLEX(tan)
HKND_UFUNC_COMPLEX(sinh)
HKND_UFUNC_COMPLEX(cosh)
HKND_UFUNC_COMPLEX(tanh)
#undef HKND_UFUNC_COMPLEX

template <typename A>
auto sign(const ndarray<A>& a) {
    return elementwise_unary(a, [](A x) -> A {
        return static_cast<A>((x > A{}) - (x < A{}));
    });
}
template <typename A>
Mask isnan(const ndarray<A>& a) {
    return elementwise_unary(a, [](A x) -> uint8_t {
        return std::isnan(static_cast<double>(x)) ? uint8_t{1} : uint8_t{0};
    });
}
template <typename A>
Mask isinf(const ndarray<A>& a) {
    return elementwise_unary(a, [](A x) -> uint8_t {
        return std::isinf(static_cast<double>(x)) ? uint8_t{1} : uint8_t{0};
    });
}
template <typename A, typename B>
auto pow(const ndarray<A>& a, const ndarray<B>& b) {
    return elementwise(a, b, [](A x, B y) {
        return std::pow(static_cast<double>(x), static_cast<double>(y));
    });
}
template <typename A>
auto pow(const ndarray<A>& a, double exponent) {
    return elementwise_scalar(a, exponent, [](A x, double e) {
        return std::pow(static_cast<double>(x), e);
    });
}
template <typename A, typename B>
auto minimum(const ndarray<A>& a, const ndarray<B>& b) {
    return elementwise(a, b, [](A x, B y) { return std::min(x, y); });
}
template <typename A, typename B>
auto maximum(const ndarray<A>& a, const ndarray<B>& b) {
    return elementwise(a, b, [](A x, B y) { return std::max(x, y); });
}
template <typename A>
ndarray<A> clip(const ndarray<A>& a, A lo, A hi) {
    return elementwise_unary(a, [lo, hi](A x) {
        return std::max(lo, std::min(hi, x));
    });
}
template <typename A, typename B>
auto where(const Mask& cond, const ndarray<A>& a, const ndarray<B>& b) {
    using R = std::common_type_t<A, B>;
    Shape shape = detail::broadcast_shape(
        detail::broadcast_shape(cond.shape(), a.shape()), b.shape());
    auto out = ndarray<R>::uninitialized(shape);
    auto ca = cond + ndarray<uint8_t>(Shape{1}, uint8_t{0});  // broadcast check
    (void)ca;
    // Generic path through broadcast views materialized to `shape`.
    auto c = ndarray<uint8_t>::uninitialized(shape);
    c.assign(cond);
    auto av = ndarray<R>::uninitialized(shape);
    auto bv = ndarray<R>::uninitialized(shape);
    av.assign(a.template astype<R>());
    bv.assign(b.template astype<R>());
    for (int64_t i = 0; i < out.size(); ++i)
        out.flat(i) = c.flat(i) ? av.flat(i) : bv.flat(i);
    return out;
}
template <typename A>
ndarray<A> where(const Mask& cond, const ndarray<A>& a, A scalar) {
    return where(cond, a, ndarray<A>(Shape{1}, scalar));
}

// ---- axis reductions ------------------------------------------------------
namespace detail {
template <typename T, typename Out, typename Init, typename Combine>
ndarray<Out> reduce_axis_impl(const ndarray<T>& a, int64_t axis,
                              bool keepdims, Init init, Combine combine) {
    int64_t ax = normalize_axis(axis, a.ndim(), "reduce");
    Shape out_shape = a.shape();
    int64_t dim = out_shape[static_cast<size_t>(ax)];
    if (keepdims) out_shape[static_cast<size_t>(ax)] = 1;
    else out_shape.erase(out_shape.begin() + ax);
    auto out = ndarray<Out>::uninitialized(out_shape);
    std::vector<int64_t> full_idx(a.ndim(), 0);
    for (int64_t pos = 0; pos < out.size(); ++pos) {
        // Unravel pos into out_shape, then expand to full index.
        int64_t p = pos;
        std::vector<int64_t> oidx(out_shape.size(), 0);
        for (int64_t i = static_cast<int64_t>(out_shape.size()) - 1; i >= 0;
             --i) {
            int64_t d = out_shape[static_cast<size_t>(i)];
            oidx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        size_t oi = 0;
        for (size_t i = 0; i < a.ndim(); ++i) {
            if (static_cast<int64_t>(i) == ax) {
                full_idx[i] = 0;
                if (keepdims) ++oi;
            } else {
                full_idx[i] = oidx[oi++];
            }
        }
        Out acc = init();
        for (int64_t k = 0; k < dim; ++k) {
            full_idx[static_cast<size_t>(ax)] = k;
            acc = combine(acc, a(full_idx));
        }
        out.flat(pos) = acc;
    }
    return out;
}
}  // namespace detail

template <typename Elem>
ndarray<typename ndarray<Elem>::accum_t> ndarray<Elem>::sum(int64_t axis,
                                                      bool keepdims) const {
    return detail::reduce_axis_impl<Elem, accum_t>(
        *this, axis, keepdims, [] { return accum_t{0}; },
        [](accum_t acc, Elem v) { return acc + static_cast<accum_t>(v); });
}
template <typename Elem>
ndarray<typename ndarray<Elem>::mean_t> ndarray<Elem>::mean(
    int64_t axis, bool keepdims) const {
    int64_t ax = detail::normalize_axis(axis, ndim(), "mean");
    double dim = static_cast<double>(shape_[static_cast<size_t>(ax)]);
    auto s = sum(axis, keepdims);
    return elementwise_unary(s, [dim](accum_t v) {
        return static_cast<mean_t>(v) / dim;
    });
}
template <typename Elem>
ndarray<Elem> ndarray<Elem>::min(int64_t axis, bool keepdims) const {
    return detail::reduce_axis_impl<Elem, Elem>(
        *this, axis, keepdims,
        [] { return std::numeric_limits<Elem>::max(); },
        [](Elem acc, Elem v) { return std::min(acc, v); });
}
template <typename Elem>
ndarray<Elem> ndarray<Elem>::max(int64_t axis, bool keepdims) const {
    return detail::reduce_axis_impl<Elem, Elem>(
        *this, axis, keepdims,
        [] { return std::numeric_limits<Elem>::lowest(); },
        [](Elem acc, Elem v) { return std::max(acc, v); });
}
template <typename Elem>
ndarray<double> ndarray<Elem>::std_axis(int64_t axis, bool keepdims) const {
    auto m = mean(axis, true);  // keepdims for broadcasting
    auto diff = elementwise(*this, m, [](Elem x, double mu) {
        double d = static_cast<double>(x) - mu;
        return d * d;
    });
    auto var = diff.mean(axis, keepdims);
    return elementwise_unary(var, [](double v) { return std::sqrt(v); });
}

// ---- factories ------------------------------------------------------------
template <typename T = double>
ndarray<T> zeros(Shape shape) {
    return ndarray<T>(std::move(shape), T{});
}
template <typename T = double>
ndarray<T> ones(Shape shape) {
    return ndarray<T>(std::move(shape), T{1});
}
template <typename T = double>
ndarray<T> full(Shape shape, T value) {
    return ndarray<T>(std::move(shape), value);
}

template <typename T = double>
ndarray<T> arange(T start, T stop, T step = T{1}) {
    if (step == T{}) detail::fail("arange: step cannot be zero");
    std::vector<T> vals;
    if (step > T{}) {
        for (T v = start; v < stop; v += step) vals.push_back(v);
    } else {
        for (T v = start; v > stop; v += step) vals.push_back(v);
    }
    int64_t n = static_cast<int64_t>(vals.size());
    return ndarray<T>(Shape{n}, std::move(vals));
}
template <typename T = double>
ndarray<T> arange(T stop) {
    return arange<T>(T{}, stop, T{1});
}

template <typename T = double>
ndarray<T> linspace(double start, double stop, int64_t num = 50,
                    bool endpoint = true) {
    if (num < 0) detail::fail("linspace: num cannot be negative");
    auto out = ndarray<T>::uninitialized(Shape{num});
    if (num == 0) return out;
    double denom = endpoint ? static_cast<double>(num - 1)
                            : static_cast<double>(num);
    for (int64_t i = 0; i < num; ++i) {
        double v = num == 1 ? start
                            : start + (stop - start) *
                                          (static_cast<double>(i) / denom);
        out.flat(i) = static_cast<T>(v);
    }
    return out;
}

template <typename T = double>
ndarray<T> eye(int64_t n, int64_t m = -1, int64_t k = 0) {
    if (m < 0) m = n;
    auto out = ndarray<T>::uninitialized(Shape{n, m});
    out.fill(T{});
    for (int64_t i = 0; i < n; ++i) {
        int64_t j = i + k;
        if (j >= 0 && j < m) out(i, j) = T{1};
    }
    return out;
}
template <typename T = double>
ndarray<T> identity(int64_t n) {
    return eye<T>(n, n);
}

template <typename T>
ndarray<T> array1d(std::initializer_list<T> values) {
    auto out = ndarray<T>::uninitialized(
        Shape{static_cast<int64_t>(values.size())});
    int64_t i = 0;
    for (T v : values) out(i++) = v;
    return out;
}

template <typename T>
ndarray<T> array2d(std::initializer_list<std::initializer_list<T>> rows) {
    int64_t r = static_cast<int64_t>(rows.size());
    int64_t c = r ? static_cast<int64_t>(rows.begin()->size()) : 0;
    auto out = ndarray<T>::uninitialized(Shape{r, c});
    int64_t i = 0;
    for (const auto& row : rows) {
        if (static_cast<int64_t>(row.size()) != c)
            detail::fail("array2d: ragged rows");
        int64_t j = 0;
        for (T v : row) out(i, j++) = v;
        ++i;
    }
    return out;
}

// Deterministic by default (fixed seed) so tests and demos reproduce.
template <typename T = double>
ndarray<T> random_uniform(Shape shape, double lo = 0.0, double hi = 1.0,
                          uint64_t seed = 12345) {
    auto out = ndarray<T>::uninitialized(std::move(shape));
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(lo, hi);
    for (int64_t i = 0; i < out.size(); ++i)
        out.flat(i) = static_cast<T>(dist(rng));
    return out;
}
template <typename T = double>
ndarray<T> random_normal(Shape shape, double mean = 0.0, double stddev = 1.0,
                         uint64_t seed = 12345) {
    auto out = ndarray<T>::uninitialized(std::move(shape));
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(mean, stddev);
    for (int64_t i = 0; i < out.size(); ++i)
        out.flat(i) = static_cast<T>(dist(rng));
    return out;
}
inline ndarray<int64_t> randint(Shape shape, int64_t lo, int64_t hi,
                                uint64_t seed = 12345) {
    if (hi <= lo) detail::fail("randint: hi must be greater than lo");
    auto out = ndarray<int64_t>::uninitialized(std::move(shape));
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> dist(lo, hi - 1);
    for (int64_t i = 0; i < out.size(); ++i) out.flat(i) = dist(rng);
    return out;
}

// xy-indexing meshgrid, like NumPy's default.
template <typename T>
std::pair<ndarray<T>, ndarray<T>> meshgrid(const ndarray<T>& x,
                                           const ndarray<T>& y) {
    if (x.ndim() != 1 || y.ndim() != 1)
        detail::fail("meshgrid: inputs must be 1-d");
    auto X = ndarray<T>::uninitialized(Shape{y.size(), x.size()});
    auto Y = ndarray<T>::uninitialized(Shape{y.size(), x.size()});
    for (int64_t i = 0; i < y.size(); ++i)
        for (int64_t j = 0; j < x.size(); ++j) {
            X(i, j) = x.flat(j);
            Y(i, j) = y.flat(i);
        }
    return {X, Y};
}

// ---- shape manipulation ---------------------------------------------------
template <typename T>
ndarray<T> expand_dims(const ndarray<T>& a, int64_t axis) {
    int64_t ax = axis < 0 ? axis + static_cast<int64_t>(a.ndim()) + 1 : axis;
    if (ax < 0 || ax > static_cast<int64_t>(a.ndim()))
        detail::fail("expand_dims: axis out of range");
    Shape s = a.shape();
    s.insert(s.begin() + ax, 1);
    return a.reshape(s);  // view if contiguous, copy otherwise
}
template <typename T>
ndarray<T> squeeze(const ndarray<T>& a) {
    Shape s;
    for (int64_t d : a.shape())
        if (d != 1) s.push_back(d);
    return a.reshape(s);
}
template <typename T>
ndarray<T> squeeze(const ndarray<T>& a, int64_t axis) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "squeeze");
    if (a.shape()[static_cast<size_t>(ax)] != 1)
        detail::fail("squeeze: axis size is not 1");
    Shape s = a.shape();
    s.erase(s.begin() + ax);
    return a.reshape(s);
}
template <typename T>
ndarray<T> flip(const ndarray<T>& a, int64_t axis = 0) {
    Range r;
    r.step = -1;
    return a.slice(axis, r);
}

template <typename T>
ndarray<T> concatenate(const std::vector<ndarray<T>>& arrays, int64_t axis) {
    if (arrays.empty()) detail::fail("concatenate: no arrays given");
    int64_t ax = detail::normalize_axis(axis, arrays[0].ndim(),
                                        "concatenate");
    Shape out_shape = arrays[0].shape();
    int64_t total = 0;
    for (const auto& a : arrays) {
        if (a.ndim() != arrays[0].ndim())
            detail::fail("concatenate: ndim mismatch");
        for (size_t i = 0; i < a.ndim(); ++i) {
            if (static_cast<int64_t>(i) == ax) continue;
            if (a.shape()[i] != out_shape[i])
                detail::fail("concatenate: shape mismatch off the axis");
        }
        total += a.shape()[static_cast<size_t>(ax)];
    }
    out_shape[static_cast<size_t>(ax)] = total;
    auto out = ndarray<T>::uninitialized(out_shape);
    Strides out_strides = detail::contiguous_strides(out_shape);
    int64_t offset = 0;
    std::vector<int64_t> idx(arrays[0].ndim(), 0);
    for (const auto& a : arrays) {
        for (int64_t pos = 0; pos < a.size(); ++pos) {
            int64_t p = pos;
            for (int64_t i = static_cast<int64_t>(a.ndim()) - 1; i >= 0; --i) {
                int64_t d = a.shape()[static_cast<size_t>(i)];
                idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
                p = d == 0 ? 0 : p / d;
            }
            idx[static_cast<size_t>(ax)] += offset;
            int64_t dest = 0;
            for (size_t i = 0; i < idx.size(); ++i)
                dest += idx[i] * out_strides[i];
            out.flat(dest) = a.flat(pos);
        }
        offset += a.shape()[static_cast<size_t>(ax)];
    }
    return out;
}

template <typename T>
ndarray<T> concatenate(std::initializer_list<ndarray<T>> arrays,
                       int64_t axis) {
    return concatenate(std::vector<ndarray<T>>(arrays), axis);
}

template <typename T>
ndarray<T> stack(const std::vector<ndarray<T>>& arrays, int64_t axis = 0) {
    std::vector<ndarray<T>> expanded;
    expanded.reserve(arrays.size());
    for (const auto& a : arrays) expanded.push_back(expand_dims(a, axis));
    return concatenate(expanded, axis < 0 ? axis + 1 : axis);
}
template <typename T>
ndarray<T> stack(std::initializer_list<ndarray<T>> arrays,
                 int64_t axis = 0) {
    return stack(std::vector<ndarray<T>>(arrays), axis);
}
template <typename T>
ndarray<T> hstack(const std::vector<ndarray<T>>& arrays) {
    return concatenate(arrays, arrays.empty() || arrays[0].ndim() == 1 ? 0 : 1);
}
template <typename T>
ndarray<T> vstack(const std::vector<ndarray<T>>& arrays) {
    std::vector<ndarray<T>> rows;
    for (const auto& a : arrays)
        rows.push_back(a.ndim() == 1 ? expand_dims(a, 0) : a);
    return concatenate(rows, 0);
}
template <typename T>
ndarray<T> hstack(std::initializer_list<ndarray<T>> arrays) {
    return hstack(std::vector<ndarray<T>>(arrays));
}
template <typename T>
ndarray<T> vstack(std::initializer_list<ndarray<T>> arrays) {
    return vstack(std::vector<ndarray<T>>(arrays));
}

// ---- ordering / cumulative ------------------------------------------------
template <typename T>
ndarray<T> sort(const ndarray<T>& a, int64_t axis = -1) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "sort");
    ndarray<T> out = a.copy();
    int64_t dim = a.shape()[static_cast<size_t>(ax)];
    int64_t lines = dim == 0 ? 0 : a.size() / dim;
    Shape line_shape = a.shape();
    line_shape.erase(line_shape.begin() + ax);
    std::vector<int64_t> idx(a.ndim(), 0);
    std::vector<T> buf;
    buf.reserve(static_cast<size_t>(dim));
    for (int64_t line = 0; line < lines; ++line) {
        int64_t p = line;
        std::vector<int64_t> lidx(line_shape.size(), 0);
        for (int64_t i = static_cast<int64_t>(line_shape.size()) - 1; i >= 0;
             --i) {
            int64_t d = line_shape[static_cast<size_t>(i)];
            lidx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        size_t li = 0;
        for (size_t i = 0; i < a.ndim(); ++i)
            idx[i] = static_cast<int64_t>(i) == ax ? 0 : lidx[li++];
        buf.clear();
        for (int64_t k = 0; k < dim; ++k) {
            idx[static_cast<size_t>(ax)] = k;
            buf.push_back(out(idx));
        }
        std::sort(buf.begin(), buf.end());
        for (int64_t k = 0; k < dim; ++k) {
            idx[static_cast<size_t>(ax)] = k;
            out(idx) = buf[static_cast<size_t>(k)];
        }
    }
    return out;
}

template <typename T>
ndarray<int64_t> argsort(const ndarray<T>& a) {
    if (a.ndim() != 1) detail::fail("argsort: v0.1 supports 1-d only");
    std::vector<int64_t> idx(static_cast<size_t>(a.size()));
    std::iota(idx.begin(), idx.end(), int64_t{0});
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t i, int64_t j) {
        return a.flat(i) < a.flat(j);
    });
    return ndarray<int64_t>(Shape{a.size()}, std::move(idx));
}

template <typename T>
auto cumsum(const ndarray<T>& a, int64_t axis = -1) {
    using R = typename ndarray<T>::accum_t;
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "cumsum");
    auto out = ndarray<R>::uninitialized(a.shape());
    std::vector<int64_t> idx(a.ndim(), 0);
    for (int64_t pos = 0; pos < a.size(); ++pos) {
        int64_t p = pos;
        for (int64_t i = static_cast<int64_t>(a.ndim()) - 1; i >= 0; --i) {
            int64_t d = a.shape()[static_cast<size_t>(i)];
            idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        R v = static_cast<R>(a(idx));
        if (idx[static_cast<size_t>(ax)] > 0) {
            std::vector<int64_t> prev = idx;
            prev[static_cast<size_t>(ax)] -= 1;
            v += out(prev);
        }
        out(idx) = v;
    }
    return out;
}

template <typename T>
ndarray<T> diff(const ndarray<T>& a, int64_t axis = -1) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "diff");
    Shape s = a.shape();
    if (s[static_cast<size_t>(ax)] == 0)
        detail::fail("diff: axis is empty");
    s[static_cast<size_t>(ax)] -= 1;
    auto out = ndarray<T>::uninitialized(s);
    std::vector<int64_t> idx(a.ndim(), 0);
    for (int64_t pos = 0; pos < out.size(); ++pos) {
        int64_t p = pos;
        for (int64_t i = static_cast<int64_t>(s.size()) - 1; i >= 0; --i) {
            int64_t d = s[static_cast<size_t>(i)];
            idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        std::vector<int64_t> next = idx;
        next[static_cast<size_t>(ax)] += 1;
        out.flat(pos) = static_cast<T>(a(next) - a(idx));
    }
    return out;
}

template <typename T>
ndarray<T> unique(const ndarray<T>& a) {
    std::vector<T> vals = a.to_vector();
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    int64_t n = static_cast<int64_t>(vals.size());
    return ndarray<T>(Shape{n}, std::move(vals));
}

inline std::vector<int64_t> nonzero(const Mask& mask) {
    std::vector<int64_t> out;
    for (int64_t i = 0; i < mask.size(); ++i)
        if (mask.flat(i)) out.push_back(i);
    return out;
}

// ---- matmul / linalg ------------------------------------------------------
namespace detail {
template <typename R>
void matmul_builtin(const R* HKND_RESTRICT pa, const R* HKND_RESTRICT pb,
                    R* HKND_RESTRICT po, int64_t m, int64_t n, int64_t k) {
    std::fill(po, po + m * n, R{});
    int64_t rows_per_thread =
        std::max<int64_t>(1, (int64_t{1} << 22) / std::max<int64_t>(n * k, 1));
    if (k > 64 && n >= 64) {
        std::vector<R> panel(static_cast<size_t>(64 * n));
        for (int64_t kk0 = 0; kk0 < k; kk0 += 64) {
            int64_t kb = std::min<int64_t>(64, k - kk0);
            std::copy(pb + kk0 * n, pb + (kk0 + kb) * n, panel.begin());
            const R* HKND_RESTRICT pp = panel.data();
            parallel_for(m, rows_per_thread,
                         [&](int64_t begin, int64_t end, int) {
                             for (int64_t i = begin; i < end; ++i) {
                                 R* HKND_RESTRICT row = po + i * n;
                                 for (int64_t kk = 0; kk < kb; ++kk) {
                                     R aik = pa[i * k + kk0 + kk];
                                     const R* HKND_RESTRICT brow =
                                         pp + kk * n;
                                     for (int64_t j = 0; j < n; ++j)
                                         row[j] += aik * brow[j];
                                 }
                             }
                         });
        }
    } else {
        parallel_for(m, rows_per_thread,
                     [&](int64_t begin, int64_t end, int) {
                         for (int64_t i = begin; i < end; ++i) {
                             R* HKND_RESTRICT row = po + i * n;
                             for (int64_t kk = 0; kk < k; ++kk) {
                                 R aik = pa[i * k + kk];
                                 const R* HKND_RESTRICT brow = pb + kk * n;
                                 for (int64_t j = 0; j < n; ++j)
                                     row[j] += aik * brow[j];
                             }
                         }
                     });
    }
}

// One-time calibration: is the auto-detected BLAS actually faster than
// the built-in kernel on this machine? (Reference BLAS is not.)
inline bool blas_is_faster() {
    static bool faster = [] {
        if (!blas_fns().dgemm) return false;
        const int64_t n = 384;
        std::vector<double> A(static_cast<size_t>(n * n), 0.5);
        std::vector<double> B(static_cast<size_t>(n * n), 0.25);
        std::vector<double> C(static_cast<size_t>(n * n), 0.0);
        auto time_it = [&](auto&& fn) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0)
                .count();
        };
        double builtin_ms = time_it([&] {
            matmul_builtin<double>(A.data(), B.data(), C.data(), n, n, n);
        });
        int nn = static_cast<int>(n);
        double alpha = 1.0, beta = 0.0;
        double blas_ms = time_it([&] {
            blas_fns().dgemm("N", "N", &nn, &nn, &nn, &alpha, B.data(), &nn,
                             A.data(), &nn, &beta, C.data(), &nn);
        });
        return blas_ms < builtin_ms;
    }();
    return faster;
}

template <typename R>
ndarray<R> matmul2d(const ndarray<R>& a_in, const ndarray<R>& b_in) {
    int64_t m = a_in.shape()[0], k = a_in.shape()[1];
    int64_t k2 = b_in.shape()[0], n = b_in.shape()[1];
    if (k != k2)
        fail("matmul: inner dimensions " + std::to_string(k) + " and " +
             std::to_string(k2) + " do not match");
    ndarray<R> a = a_in.is_contiguous() ? a_in : a_in.copy();
    ndarray<R> b = b_in.is_contiguous() ? b_in : b_in.copy();
    auto out = ndarray<R>::uninitialized(Shape{m, n});
    const R* HKND_RESTRICT pa = a.data();
    const R* HKND_RESTRICT pb = b.data();
    R* HKND_RESTRICT po = out.data();
    if (use_blas() && blas_is_faster() &&
        m * n * k >= (int64_t{1} << 18)) {
        // Row-major C = A*B via column-major C^T = B^T * A^T.
        int mm = static_cast<int>(m), nn = static_cast<int>(n),
            kk = static_cast<int>(k);
        if constexpr (std::is_same<R, double>::value) {
            double alpha = 1.0, beta = 0.0;
            blas_fns().dgemm("N", "N", &nn, &mm, &kk, &alpha, pb, &nn, pa,
                             &kk, &beta, po, &nn);
            return out;
        } else if constexpr (std::is_same<R, float>::value) {
            float alpha = 1.0f, beta = 0.0f;
            blas_fns().sgemm("N", "N", &nn, &mm, &kk, &alpha, pb, &nn, pa,
                             &kk, &beta, po, &nn);
            return out;
        }
    }
    matmul_builtin<R>(pa, pb, po, m, n, k);
    return out;
}
}  // namespace detail

// True when a system BLAS was auto-detected AND calibration found it
// faster than the built-in kernel on this machine.
inline bool blas_auto_selected() {
    return use_blas() && detail::blas_is_faster();
}

template <typename A, typename B>
ndarray<std::common_type_t<A, B>> matmul_batched(const ndarray<A>& a,
                                                 const ndarray<B>& b);

template <typename A, typename B>
auto matmul(const ndarray<A>& a, const ndarray<B>& b) {
    using R = std::common_type_t<A, B>;
    if (a.ndim() == 0 || b.ndim() == 0)
        detail::fail("matmul: 0-d operands are not allowed");
    if (a.ndim() > 2 || b.ndim() > 2) return matmul_batched(a, b);
    ndarray<R> ar = a.template astype<R>();
    ndarray<R> br = b.template astype<R>();
    if (a.ndim() == 1 && b.ndim() == 1) {
        if (a.size() != b.size())
            detail::fail("matmul: vector lengths do not match");
        R acc{};
        for (int64_t i = 0; i < a.size(); ++i)
            acc += ar.flat(i) * br.flat(i);
        auto out = ndarray<R>::uninitialized(Shape{});
        out.flat(0) = acc;
        return out;
    }
    if (a.ndim() == 2 && b.ndim() == 1) {
        auto m = detail::matmul2d<R>(ar, br.reshape({br.size(), 1}));
        return m.reshape({m.shape()[0]});
    }
    if (a.ndim() == 1 && b.ndim() == 2) {
        auto m = detail::matmul2d<R>(ar.reshape({1, ar.size()}), br);
        return m.reshape({m.shape()[1]});
    }
    return detail::matmul2d<R>(ar, br);
}

template <typename A, typename B>
auto dot(const ndarray<A>& a, const ndarray<B>& b) {
    return matmul(a, b);
}
template <typename A, typename B>
auto inner(const ndarray<A>& a, const ndarray<B>& b) {
    if (a.ndim() != 1 || b.ndim() != 1 || a.size() != b.size())
        detail::fail("inner: need two 1-d arrays of equal length");
    return matmul(a, b).flat(0);
}
template <typename A, typename B>
auto outer(const ndarray<A>& a, const ndarray<B>& b) {
    using R = std::common_type_t<A, B>;
    auto out = ndarray<R>::uninitialized(Shape{a.size(), b.size()});
    for (int64_t i = 0; i < a.size(); ++i)
        for (int64_t j = 0; j < b.size(); ++j)
            out(i, j) = static_cast<R>(a.flat(i)) * static_cast<R>(b.flat(j));
    return out;
}
template <typename A, typename B>
auto cross(const ndarray<A>& a, const ndarray<B>& b) {
    using R = std::common_type_t<A, B>;
    if (a.size() != 3 || b.size() != 3)
        detail::fail("cross: need two length-3 vectors");
    auto out = ndarray<R>::uninitialized(Shape{3});
    out.flat(0) = static_cast<R>(a.flat(1) * b.flat(2) - a.flat(2) * b.flat(1));
    out.flat(1) = static_cast<R>(a.flat(2) * b.flat(0) - a.flat(0) * b.flat(2));
    out.flat(2) = static_cast<R>(a.flat(0) * b.flat(1) - a.flat(1) * b.flat(0));
    return out;
}

template <typename T>
ndarray<T> diag(const ndarray<T>& v) {
    if (v.ndim() != 1) detail::fail("diag: input must be 1-d");
    auto out = ndarray<T>::uninitialized(Shape{v.size(), v.size()});
    out.fill(T{});
    for (int64_t i = 0; i < v.size(); ++i) out(i, i) = v.flat(i);
    return out;
}
template <typename T>
ndarray<T> diagonal(const ndarray<T>& a) {
    if (a.ndim() != 2) detail::fail("diagonal: input must be 2-d");
    int64_t n = std::min(a.shape()[0], a.shape()[1]);
    auto out = ndarray<T>::uninitialized(Shape{n});
    for (int64_t i = 0; i < n; ++i) out.flat(i) = a(i, i);
    return out;
}
template <typename T>
typename ndarray<T>::accum_t trace(const ndarray<T>& a) {
    return diagonal(a).sum();
}

namespace linalg {

// Solve A x = b (A square 2-d, b 1-d or 2-d) by Gaussian elimination
// with partial pivoting.
template <typename A, typename B>
ndarray<double> solve(const ndarray<A>& a_in, const ndarray<B>& b_in) {
    if (a_in.ndim() != 2 || a_in.shape()[0] != a_in.shape()[1])
        detail::fail("linalg::solve: A must be square 2-d");
    int64_t n = a_in.shape()[0];
    bool b_is_vec = b_in.ndim() == 1;
    ndarray<double> b = b_is_vec
                            ? b_in.template astype<double>().reshape({n, 1})
                            : b_in.template astype<double>();
    if (b.ndim() != 2 || b.shape()[0] != n)
        detail::fail("linalg::solve: b has incompatible shape");
    int64_t nrhs = b.shape()[1];
    auto aug = ndarray<double>::uninitialized(Shape{n, n + nrhs});
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j)
            aug(i, j) = static_cast<double>(a_in(i, j));
        for (int64_t j = 0; j < nrhs; ++j) aug(i, n + j) = b(i, j);
    }
    for (int64_t col = 0; col < n; ++col) {
        int64_t pivot = col;
        double best = std::fabs(aug(col, col));
        for (int64_t r = col + 1; r < n; ++r) {
            double v = std::fabs(aug(r, col));
            if (v > best) { best = v; pivot = r; }
        }
        if (best < 1e-300) detail::fail("linalg::solve: singular matrix");
        if (pivot != col)
            for (int64_t j = 0; j < n + nrhs; ++j)
                std::swap(aug(col, j), aug(pivot, j));
        double d = aug(col, col);
        for (int64_t r = col + 1; r < n; ++r) {
            double f = aug(r, col) / d;
            if (f == 0.0) continue;
            for (int64_t j = col; j < n + nrhs; ++j)
                aug(r, j) -= f * aug(col, j);
        }
    }
    auto x = ndarray<double>::uninitialized(Shape{n, nrhs});
    for (int64_t i = n - 1; i >= 0; --i) {
        for (int64_t rhs = 0; rhs < nrhs; ++rhs) {
            double s = aug(i, n + rhs);
            for (int64_t j = i + 1; j < n; ++j) s -= aug(i, j) * x(j, rhs);
            x(i, rhs) = s / aug(i, i);
        }
    }
    return b_is_vec ? x.reshape({n}) : x;
}

template <typename A>
ndarray<double> inv(const ndarray<A>& a) {
    if (a.ndim() != 2 || a.shape()[0] != a.shape()[1])
        detail::fail("linalg::inv: A must be square 2-d");
    return solve(a, eye<double>(a.shape()[0]));
}

template <typename A>
double det(const ndarray<A>& a_in) {
    if (a_in.ndim() != 2 || a_in.shape()[0] != a_in.shape()[1])
        detail::fail("linalg::det: A must be square 2-d");
    int64_t n = a_in.shape()[0];
    ndarray<double> a = a_in.template astype<double>().copy();
    double result = 1.0;
    for (int64_t col = 0; col < n; ++col) {
        int64_t pivot = col;
        double best = std::fabs(a(col, col));
        for (int64_t r = col + 1; r < n; ++r) {
            double v = std::fabs(a(r, col));
            if (v > best) { best = v; pivot = r; }
        }
        if (best < 1e-300) return 0.0;
        if (pivot != col) {
            for (int64_t j = 0; j < n; ++j) std::swap(a(col, j), a(pivot, j));
            result = -result;
        }
        result *= a(col, col);
        for (int64_t r = col + 1; r < n; ++r) {
            double f = a(r, col) / a(col, col);
            for (int64_t j = col; j < n; ++j) a(r, j) -= f * a(col, j);
        }
    }
    return result;
}

// L2 norm for vectors, Frobenius norm for matrices.
template <typename A>
double norm(const ndarray<A>& a) {
    double acc = 0;
    for (int64_t i = 0; i < a.size(); ++i) {
        if constexpr (detail::is_complex<A>::value) {
            acc += std::norm(a.flat(i));
        } else {
            double v = static_cast<double>(a.flat(i));
            acc += v * v;
        }
    }
    return std::sqrt(acc);
}

}  // namespace linalg

// ---- comparison helpers ---------------------------------------------------
template <typename A, typename B>
bool array_equal(const ndarray<A>& a, const ndarray<B>& b) {
    if (a.shape() != b.shape()) return false;
    for (int64_t i = 0; i < a.size(); ++i)
        if (!(a.flat(i) == b.flat(i))) return false;
    return true;
}
template <typename A, typename B>
bool allclose(const ndarray<A>& a, const ndarray<B>& b, double rtol = 1e-5,
              double atol = 1e-8) {
    Shape shape = detail::broadcast_shape(a.shape(), b.shape());
    auto av = ndarray<double>::uninitialized(shape);
    auto bv = ndarray<double>::uninitialized(shape);
    av.assign(a.template astype<double>());
    bv.assign(b.template astype<double>());
    for (int64_t i = 0; i < av.size(); ++i) {
        double x = av.flat(i), y = bv.flat(i);
        if (std::isnan(x) && std::isnan(y)) continue;
        if (std::fabs(x - y) > atol + rtol * std::fabs(y)) return false;
    }
    return true;
}

// ---- printing -------------------------------------------------------------
namespace detail {
template <typename T>
std::string format_scalar(T v) {
    std::ostringstream os;
    if constexpr (is_complex<T>::value) {
        os << std::setprecision(6) << std::defaultfloat << v.real()
           << (v.imag() < 0 ? "" : "+") << v.imag() << "j";
    } else if constexpr (std::is_floating_point<T>::value) {
        os << std::setprecision(6) << std::defaultfloat
           << static_cast<double>(v);
    } else {
        os << static_cast<int64_t>(v);
    }
    return os.str();
}

template <typename T>
void print_rec(std::ostream& os, const ndarray<T>& a, size_t axis,
               std::vector<int64_t>& idx, int depth) {
    if (axis == a.ndim()) {
        os << format_scalar(a(idx));
        return;
    }
    int64_t dim = a.shape()[axis];
    os << "[";
    auto emit = [&](int64_t i) {
        idx[axis] = i;
        if (axis + 1 < a.ndim() && i > 0) os << "\n" << std::string(depth + 1, ' ');
        print_rec(os, a, axis + 1, idx, depth + 1);
    };
    if (dim <= 12) {
        for (int64_t i = 0; i < dim; ++i) {
            if (i) os << (axis + 1 == a.ndim() ? " " : "");
            emit(i);
        }
    } else {
        for (int64_t i = 0; i < 3; ++i) {
            if (i) os << (axis + 1 == a.ndim() ? " " : "");
            emit(i);
        }
        os << (axis + 1 == a.ndim() ? " ... " : "\n ...\n");
        for (int64_t i = dim - 3; i < dim; ++i) {
            if (i > dim - 3) os << (axis + 1 == a.ndim() ? " " : "");
            emit(i);
        }
    }
    os << "]";
}
}  // namespace detail

template <typename T>
std::ostream& operator<<(std::ostream& os, const ndarray<T>& a) {
    if (a.ndim() == 0) {
        os << detail::format_scalar(a.flat(0));
        return os;
    }
    std::vector<int64_t> idx(a.ndim(), 0);
    detail::print_rec(os, a, 0, idx, 0);
    return os;
}
template <typename T>
std::string to_string(const ndarray<T>& a) {
    std::ostringstream os;
    os << a;
    return os.str();
}


// ---- fancy indexing -------------------------------------------------------
// Integer-array and boolean-mask indexing, NumPy-style. All of these
// return copies (advanced indexing never aliases, same as NumPy).

// Gather along one axis: out[..., idx, ...] = a[..., indices[idx], ...]
// Output shape is a.shape with the axis dimension replaced by
// indices.shape (NumPy's take with an axis).
template <typename T>
ndarray<T> take(const ndarray<T>& a, const ndarray<int64_t>& indices,
                int64_t axis = 0) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "take");
    Shape out_shape;
    for (size_t i = 0; i < a.ndim(); ++i) {
        if (static_cast<int64_t>(i) == ax) {
            out_shape.insert(out_shape.end(), indices.shape().begin(),
                             indices.shape().end());
        } else {
            out_shape.push_back(a.shape()[i]);
        }
    }
    auto out = ndarray<T>::uninitialized(out_shape);
    int64_t dim = a.shape()[static_cast<size_t>(ax)];
    if (a.is_contiguous() && indices.is_contiguous()) {
        int64_t slice_size = 1;
        for (size_t i = static_cast<size_t>(ax) + 1; i < a.ndim(); ++i)
            slice_size *= a.shape()[i];
        int64_t outer = 1;
        for (int64_t i = 0; i < ax; ++i)
            outer *= a.shape()[static_cast<size_t>(i)];
        const T* HKND_RESTRICT pa = a.data();
        const int64_t* HKND_RESTRICT pidx = indices.data();
        T* HKND_RESTRICT po = out.data();
        int64_t total_slices = outer * indices.size();
        int64_t per_thread = std::max<int64_t>(
            1, (int64_t{1} << 18) / std::max<int64_t>(slice_size, 1));
        detail::parallel_for(
            total_slices, per_thread,
            [&](int64_t begin, int64_t end, int) {
                for (int64_t sidx = begin; sidx < end; ++sidx) {
                    if (slice_size == 1 && sidx + 16 < end) {
                        int64_t pk = (sidx + 16) % indices.size();
                        int64_t psrc = pidx[pk];
                        if (psrc < 0) psrc += dim;
                        if (psrc >= 0 && psrc < dim)
                            __builtin_prefetch(pa + psrc, 0, 0);
                    }
                    int64_t o = indices.size() == 0
                                    ? 0
                                    : sidx / indices.size();
                    int64_t k = indices.size() == 0
                                    ? 0
                                    : sidx % indices.size();
                    int64_t src = detail::normalize_index(pidx[k], dim,
                                                          "take");
                    const T* from = pa + (o * dim + src) * slice_size;
                    T* to = po + sidx * slice_size;
                    std::copy(from, from + slice_size, to);
                }
            });
        return out;
    }
    std::vector<int64_t> a_idx(a.ndim(), 0);
    std::vector<int64_t> o_idx(out_shape.size(), 0);
    for (int64_t pos = 0; pos < out.size(); ++pos) {
        int64_t p = pos;
        for (int64_t i = static_cast<int64_t>(out_shape.size()) - 1; i >= 0;
             --i) {
            int64_t d = out_shape[static_cast<size_t>(i)];
            o_idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        // Map output index -> (a index, indices index)
        size_t oi = 0;
        int64_t idx_pos = 0;
        Strides idx_strides = detail::contiguous_strides(indices.shape());
        for (size_t i = 0; i < a.ndim(); ++i) {
            if (static_cast<int64_t>(i) == ax) {
                for (size_t k = 0; k < indices.ndim(); ++k)
                    idx_pos += o_idx[oi + k] * idx_strides[k];
                oi += indices.ndim();
            } else {
                a_idx[i] = o_idx[oi++];
            }
        }
        int64_t src = detail::normalize_index(indices.flat(idx_pos), dim,
                                              "take");
        a_idx[static_cast<size_t>(ax)] = src;
        out.flat(pos) = a(a_idx);
    }
    return out;
}

// Multi-axis advanced indexing: fancy(a, {rows, cols}) gathers
// a[rows[i], cols[i]] with the index arrays broadcast together.
// Index arrays may cover fewer axes than a.ndim(); the remaining axes
// are appended whole (NumPy's rule when advanced indices come first).
template <typename T>
ndarray<T> fancy(const ndarray<T>& a,
                 const std::vector<ndarray<int64_t>>& index_arrays) {
    if (index_arrays.empty() || index_arrays.size() > a.ndim())
        detail::fail("fancy: need between 1 and ndim index arrays");
    Shape bshape = index_arrays[0].shape();
    for (size_t i = 1; i < index_arrays.size(); ++i)
        bshape = detail::broadcast_shape(bshape, index_arrays[i].shape());
    Shape out_shape = bshape;
    for (size_t i = index_arrays.size(); i < a.ndim(); ++i)
        out_shape.push_back(a.shape()[i]);
    auto out = ndarray<T>::uninitialized(out_shape);
    // Materialize broadcast index arrays for simple flat access.
    std::vector<ndarray<int64_t>> idxs;
    for (const auto& ia : index_arrays) {
        auto m = ndarray<int64_t>::uninitialized(bshape);
        m.assign(ia);
        idxs.push_back(m);
    }
    int64_t tail = 1;
    for (size_t i = index_arrays.size(); i < a.ndim(); ++i)
        tail *= a.shape()[i];
    std::vector<int64_t> a_idx(a.ndim(), 0);
    int64_t bsize = detail::numel(bshape);
    for (int64_t bpos = 0; bpos < bsize; ++bpos) {
        for (size_t ax = 0; ax < idxs.size(); ++ax)
            a_idx[ax] = detail::normalize_index(idxs[ax].flat(bpos),
                                                a.shape()[ax], "fancy");
        for (int64_t t = 0; t < tail; ++t) {
            int64_t p = t;
            for (int64_t i = static_cast<int64_t>(a.ndim()) - 1;
                 i >= static_cast<int64_t>(idxs.size()); --i) {
                int64_t d = a.shape()[static_cast<size_t>(i)];
                a_idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
                p = d == 0 ? 0 : p / d;
            }
            out.flat(bpos * tail + t) = a(a_idx);
        }
    }
    return out;
}
template <typename T>
ndarray<T> fancy(const ndarray<T>& a,
                 std::initializer_list<ndarray<int64_t>> index_arrays) {
    return fancy(a, std::vector<ndarray<int64_t>>(index_arrays));
}

// Boolean mask indexing. Two NumPy forms:
//  - mask.shape == a.shape        -> 1-d array of elements where mask
//  - mask is 1-d, len == a.shape[0] -> rows of a where mask
template <typename T>
ndarray<T> boolean_index(const ndarray<T>& a, const Mask& mask) {
    if (mask.shape() == a.shape()) {
        if (a.is_contiguous() && mask.is_contiguous()) {
            int64_t total = a.size();
            int threads = detail::num_threads_ref();
            std::vector<int64_t> counts(static_cast<size_t>(threads), 0);
            const uint8_t* HKND_RESTRICT pm = mask.data();
            const T* HKND_RESTRICT pa = a.data();
            detail::parallel_for(
                total, int64_t{1} << 20,
                [&](int64_t begin, int64_t end, int slot) {
                    int64_t n = 0;
                    for (int64_t i = begin; i < end; ++i) n += pm[i] ? 1 : 0;
                    counts[static_cast<size_t>(slot)] = n;
                });
            std::vector<int64_t> offsets(static_cast<size_t>(threads), 0);
            int64_t running = 0;
            for (int t = 0; t < threads; ++t) {
                offsets[static_cast<size_t>(t)] = running;
                running += counts[static_cast<size_t>(t)];
            }
            auto out = ndarray<T>::uninitialized(Shape{running});
            T* HKND_RESTRICT po = out.data();
            detail::parallel_for(
                total, int64_t{1} << 20,
                [&](int64_t begin, int64_t end, int slot) {
                    int64_t w = offsets[static_cast<size_t>(slot)];
                    for (int64_t i = begin; i < end; ++i)
                        if (pm[i]) po[w++] = pa[i];
                });
            return out;
        }
        std::vector<T> vals;
        for (int64_t i = 0; i < a.size(); ++i)
            if (mask.flat(i)) vals.push_back(a.flat(i));
        int64_t n = static_cast<int64_t>(vals.size());
        return ndarray<T>(Shape{n}, std::move(vals));
    }
    if (mask.ndim() == 1 && a.ndim() >= 1 &&
        mask.size() == a.shape()[0]) {
        std::vector<int64_t> rows;
        for (int64_t i = 0; i < mask.size(); ++i)
            if (mask.flat(i)) rows.push_back(i);
        int64_t nrows = static_cast<int64_t>(rows.size());
        ndarray<int64_t> idx(Shape{nrows}, std::move(rows));
        return take(a, idx, 0);
    }
    detail::fail("boolean_index: mask shape " +
                 detail::shape_str(mask.shape()) +
                 " does not match array shape " +
                 detail::shape_str(a.shape()));
}

// In-place fancy assignment along an axis (NumPy: a[indices] = values
// for axis 0). Values broadcast against the gathered shape.
template <typename T>
void put(ndarray<T>& a, const ndarray<int64_t>& indices,
         const ndarray<T>& values, int64_t axis = 0) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "put");
    Shape gathered;
    for (size_t i = 0; i < a.ndim(); ++i) {
        if (static_cast<int64_t>(i) == ax) {
            gathered.insert(gathered.end(), indices.shape().begin(),
                            indices.shape().end());
        } else {
            gathered.push_back(a.shape()[i]);
        }
    }
    auto vals = ndarray<T>::uninitialized(gathered);
    vals.assign(values);
    int64_t dim = a.shape()[static_cast<size_t>(ax)];
    std::vector<int64_t> a_idx(a.ndim(), 0);
    std::vector<int64_t> o_idx(gathered.size(), 0);
    Strides idx_strides = detail::contiguous_strides(indices.shape());
    for (int64_t pos = 0; pos < vals.size(); ++pos) {
        int64_t p = pos;
        for (int64_t i = static_cast<int64_t>(gathered.size()) - 1; i >= 0;
             --i) {
            int64_t d = gathered[static_cast<size_t>(i)];
            o_idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        size_t oi = 0;
        int64_t idx_pos = 0;
        for (size_t i = 0; i < a.ndim(); ++i) {
            if (static_cast<int64_t>(i) == ax) {
                for (size_t k = 0; k < indices.ndim(); ++k)
                    idx_pos += o_idx[oi + k] * idx_strides[k];
                oi += indices.ndim();
            } else {
                a_idx[i] = o_idx[oi++];
            }
        }
        a_idx[static_cast<size_t>(ax)] =
            detail::normalize_index(indices.flat(idx_pos), dim, "put");
        a(a_idx) = vals.flat(pos);
    }
}
template <typename T>
void put(ndarray<T>& a, const ndarray<int64_t>& indices, T value,
         int64_t axis = 0) {
    put(a, indices, ndarray<T>(Shape{1}, value), axis);
}

// Accumulating scatter (NumPy: np.add.at). Duplicate indices accumulate
// instead of overwriting — the particle-deposition / histogram pattern.
template <typename T>
void add_at(ndarray<T>& a, const ndarray<int64_t>& indices,
            const ndarray<T>& values, int64_t axis = 0) {
    if (indices.ndim() != 1)
        detail::fail("add_at: indices must be 1-d in v0.2");
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "add_at");
    if (a.ndim() == 1 && a.is_contiguous() && indices.is_contiguous() &&
        (values.size() == 1 || values.size() == indices.size())) {
        T* HKND_RESTRICT pa = a.data();
        const int64_t* HKND_RESTRICT pidx = indices.data();
        int64_t dim = a.shape()[0];
        for (int64_t k = 0; k < indices.size(); ++k) {
            int64_t dst = detail::normalize_index(pidx[k], dim, "add_at");
            pa[dst] = static_cast<T>(
                pa[dst] + (values.size() == 1 ? values.flat(0)
                                              : values.flat(k)));
        }
        return;
    }
    int64_t dim = a.shape()[static_cast<size_t>(ax)];
    // values: scalar-broadcastable, or one gathered slice per index.
    Shape slice_shape = a.shape();
    slice_shape.erase(slice_shape.begin() + ax);
    int64_t slice_size = detail::numel(slice_shape);
    bool per_index = values.size() == indices.size() * slice_size &&
                     values.size() != 1;
    if (!per_index && values.size() != 1 && values.size() != slice_size)
        detail::fail("add_at: values size does not match indices");
    std::vector<int64_t> a_idx(a.ndim(), 0);
    for (int64_t k = 0; k < indices.size(); ++k) {
        a_idx[static_cast<size_t>(ax)] =
            detail::normalize_index(indices.flat(k), dim, "add_at");
        for (int64_t t = 0; t < slice_size; ++t) {
            int64_t p = t;
            std::vector<int64_t> s_idx(slice_shape.size(), 0);
            for (int64_t i = static_cast<int64_t>(slice_shape.size()) - 1;
                 i >= 0; --i) {
                int64_t d = slice_shape[static_cast<size_t>(i)];
                s_idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
                p = d == 0 ? 0 : p / d;
            }
            size_t si = 0;
            for (size_t i = 0; i < a.ndim(); ++i)
                if (static_cast<int64_t>(i) != ax) a_idx[i] = s_idx[si++];
            T v = per_index ? values.flat(k * slice_size + t)
                            : values.flat(values.size() == 1 ? 0 : t);
            a(a_idx) = static_cast<T>(a(a_idx) + v);
        }
    }
}
template <typename T>
void add_at(ndarray<T>& a, const ndarray<int64_t>& indices, T value,
            int64_t axis = 0) {
    add_at(a, indices, ndarray<T>(Shape{1}, value), axis);
}

// Coordinates of true elements, shape (count, ndim) — np.argwhere.
inline ndarray<int64_t> argwhere(const Mask& mask) {
    int64_t count = mask.count_nonzero();
    auto out = ndarray<int64_t>::uninitialized(
        Shape{count, static_cast<int64_t>(mask.ndim())});
    int64_t row = 0;
    std::vector<int64_t> idx(mask.ndim(), 0);
    for (int64_t pos = 0; pos < mask.size(); ++pos) {
        if (!mask.flat(pos)) continue;
        int64_t p = pos;
        for (int64_t i = static_cast<int64_t>(mask.ndim()) - 1; i >= 0; --i) {
            int64_t d = mask.shape()[static_cast<size_t>(i)];
            idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        for (size_t i = 0; i < mask.ndim(); ++i)
            out(row, static_cast<int64_t>(i)) = idx[i];
        ++row;
    }
    return out;
}

// Per-axis index arrays of true elements — np.where(mask).
inline std::vector<ndarray<int64_t>> where_indices(const Mask& mask) {
    auto coords = argwhere(mask);
    std::vector<ndarray<int64_t>> out;
    for (size_t ax = 0; ax < mask.ndim(); ++ax) {
        auto col = ndarray<int64_t>::uninitialized(Shape{coords.shape()[0]});
        for (int64_t i = 0; i < coords.shape()[0]; ++i)
            col.flat(i) = coords(i, static_cast<int64_t>(ax));
        out.push_back(col);
    }
    return out;
}

// Circular shift along an axis — np.roll.
template <typename T>
ndarray<T> roll(const ndarray<T>& a, int64_t shift, int64_t axis = 0) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "roll");
    int64_t dim = a.shape()[static_cast<size_t>(ax)];
    auto out = ndarray<T>::uninitialized(a.shape());
    if (dim == 0) return out;
    int64_t s = ((shift % dim) + dim) % dim;
    std::vector<int64_t> idx(a.ndim(), 0);
    for (int64_t pos = 0; pos < a.size(); ++pos) {
        int64_t p = pos;
        for (int64_t i = static_cast<int64_t>(a.ndim()) - 1; i >= 0; --i) {
            int64_t d = a.shape()[static_cast<size_t>(i)];
            idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        std::vector<int64_t> src = idx;
        src[static_cast<size_t>(ax)] =
            (idx[static_cast<size_t>(ax)] - s + dim) % dim;
        out.flat(pos) = a(src);
    }
    return out;
}

template <typename Elem>
ndarray<Elem> ndarray<Elem>::operator[](
    const ndarray<int64_t>& indices) const {
    return take(*this, indices, 0);
}
template <typename Elem>
ndarray<Elem> ndarray<Elem>::operator[](
    const ndarray<uint8_t>& mask) const {
    return boolean_index(*this, mask);
}

// ---- FFT ------------------------------------------------------------------
// NumPy-compatible conventions: forward transform unnormalized, inverse
// scaled by 1/n (norm="backward" default). Any length works: power-of-two
// lengths use iterative radix-2 Cooley-Tukey; other lengths use
// Bluestein's chirp-z algorithm on top of a power-of-two convolution.
// Input may be real or complex; output is always complex<double>
// (NumPy would give complex64 for float32 input — we promote).
template <typename T>
ndarray<T> moveaxis(const ndarray<T>& a, int64_t source, int64_t dest);

namespace fft {

enum class Norm { Backward, Forward, Ortho };

namespace detail_fft {

using cd = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

inline bool is_pow2(int64_t n) { return n > 0 && (n & (n - 1)) == 0; }

// In-place iterative radix-2 FFT. inverse=true flips the exponent sign;
// no scaling either way (caller scales).
inline void radix2(std::vector<cd>& x, bool inverse) {
    int64_t n = static_cast<int64_t>(x.size());
    // Bit-reversal permutation.
    for (int64_t i = 1, j = 0; i < n; ++i) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[static_cast<size_t>(i)],
                             x[static_cast<size_t>(j)]);
    }
    double sign = inverse ? 1.0 : -1.0;
    if (n >= 1024) {
        // Precomputed roots table: w = roots[j * (n/len)]. Recurrence
        // restarted from exact trig every 1024 entries to bound error.
        thread_local std::vector<cd> roots;
        roots.resize(static_cast<size_t>(n / 2));
        double ang = sign * 2.0 * kPi / static_cast<double>(n);
        cd step(std::cos(ang), std::sin(ang));
        cd w(1.0, 0.0);
        for (int64_t k = 0; k < n / 2; ++k) {
            if (k % 1024 == 0) {
                double a = ang * static_cast<double>(k);
                w = cd(std::cos(a), std::sin(a));
            }
            roots[static_cast<size_t>(k)] = w;
            w *= step;
        }
        cd* HKND_RESTRICT px = x.data();
        const cd* HKND_RESTRICT pr = roots.data();
        for (int64_t len = 2; len <= n; len <<= 1) {
            int64_t half = len / 2;
            int64_t stride = n / len;
            for (int64_t i = 0; i < n; i += len) {
                cd* HKND_RESTRICT base = px + i;
                for (int64_t j = 0; j < half; ++j) {
                    cd w = pr[j * stride];
                    cd t = base[j + half];
                    double vr = t.real() * w.real() - t.imag() * w.imag();
                    double vi = t.real() * w.imag() + t.imag() * w.real();
                    cd u = base[j];
                    base[j] = cd(u.real() + vr, u.imag() + vi);
                    base[j + half] = cd(u.real() - vr, u.imag() - vi);
                }
            }
        }
        return;
    }
    for (int64_t len = 2; len <= n; len <<= 1) {
        double ang = sign * 2.0 * kPi / static_cast<double>(len);
        cd wlen(std::cos(ang), std::sin(ang));
        for (int64_t i = 0; i < n; i += len) {
            cd w(1.0, 0.0);
            for (int64_t j = 0; j < len / 2; ++j) {
                cd u = x[static_cast<size_t>(i + j)];
                cd v = x[static_cast<size_t>(i + j + len / 2)] * w;
                x[static_cast<size_t>(i + j)] = u + v;
                x[static_cast<size_t>(i + j + len / 2)] = u - v;
                w *= wlen;
            }
        }
    }
}

// Bluestein chirp-z for arbitrary n, via convolution of size pow2 >= 2n-1.
inline void bluestein(std::vector<cd>& x, bool inverse) {
    int64_t n = static_cast<int64_t>(x.size());
    int64_t m = 1;
    while (m < 2 * n - 1) m <<= 1;
    double sign = inverse ? 1.0 : -1.0;
    auto chirp = [&](int64_t k) {
        // exp(sign * i * pi * k^2 / n), k^2 reduced mod 2n for accuracy.
        int64_t kk = (k * k) % (2 * n);
        double ang = sign * kPi * static_cast<double>(kk) /
                     static_cast<double>(n);
        return cd(std::cos(ang), std::sin(ang));
    };
    std::vector<cd> a(static_cast<size_t>(m), cd(0, 0));
    std::vector<cd> b(static_cast<size_t>(m), cd(0, 0));
    for (int64_t i = 0; i < n; ++i) {
        a[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] * chirp(i);
        cd c = std::conj(chirp(i));
        b[static_cast<size_t>(i)] = c;
        if (i > 0) b[static_cast<size_t>(m - i)] = c;
    }
    radix2(a, false);
    radix2(b, false);
    for (int64_t i = 0; i < m; ++i)
        a[static_cast<size_t>(i)] *= b[static_cast<size_t>(i)];
    radix2(a, true);
    double scale = 1.0 / static_cast<double>(m);
    for (int64_t i = 0; i < n; ++i)
        x[static_cast<size_t>(i)] =
            a[static_cast<size_t>(i)] * scale * chirp(i);
}

inline void transform(std::vector<cd>& x, bool inverse) {
    int64_t n = static_cast<int64_t>(x.size());
    if (n <= 1) return;
    if (is_pow2(n)) radix2(x, inverse);
    else bluestein(x, inverse);
}

inline double norm_scale(int64_t n, bool inverse, Norm norm) {
    switch (norm) {
        case Norm::Backward: return inverse ? 1.0 / n : 1.0;
        case Norm::Forward: return inverse ? 1.0 : 1.0 / n;
        case Norm::Ortho: return 1.0 / std::sqrt(static_cast<double>(n));
    }
    return 1.0;
}

// Transform every line along `axis`, with optional length n (truncate /
// zero-pad like NumPy). Input converted to complex<double> first.
template <typename T>
ndarray<cd> fft_axis(const ndarray<T>& a_in, int64_t n, int64_t axis,
                     bool inverse, Norm norm) {
    if (a_in.ndim() == 0) detail::fail("fft: input must be at least 1-d");
    int64_t ax = detail::normalize_axis(axis, a_in.ndim(), "fft");
    int64_t in_len = a_in.shape()[static_cast<size_t>(ax)];
    if (n < 0) n = in_len;
    if (n == 0) detail::fail("fft: length cannot be zero");
    Shape out_shape = a_in.shape();
    out_shape[static_cast<size_t>(ax)] = n;
    auto out = ndarray<cd>::uninitialized(out_shape);
    if (ax == static_cast<int64_t>(a_in.ndim()) - 1 && a_in.is_contiguous() &&
        n == in_len) {
        int64_t lines = out.size() / n;
        double scale = norm_scale(n, inverse, norm);
        int64_t lines_per_thread = std::max<int64_t>(
            1, (int64_t{1} << 18) / std::max<int64_t>(n, 1));
        detail::parallel_for(
            lines, lines_per_thread,
            [&](int64_t line_begin, int64_t line_end, int) {
                std::vector<cd> buf(static_cast<size_t>(n));
                for (int64_t line = line_begin; line < line_end; ++line) {
                    const T* src = a_in.data() + line * n;
                    for (int64_t k = 0; k < n; ++k) {
                        if constexpr (detail::is_complex<T>::value) {
                            buf[static_cast<size_t>(k)] =
                                static_cast<cd>(src[k]);
                        } else {
                            buf[static_cast<size_t>(k)] =
                                cd(static_cast<double>(src[k]), 0.0);
                        }
                    }
                    transform(buf, inverse);
                    cd* dst = out.data() + line * n;
                    for (int64_t k = 0; k < n; ++k)
                        dst[k] = buf[static_cast<size_t>(k)] * scale;
                }
            });
        return out;
    }
    int64_t lines = out.size() / n;
    Shape line_shape = out_shape;
    line_shape.erase(line_shape.begin() + ax);
    double scale = norm_scale(n, inverse, norm);
    int64_t lines_per_thread =
        std::max<int64_t>(1, (int64_t{1} << 18) / std::max<int64_t>(n, 1));
    detail::parallel_for(
        lines, lines_per_thread,
        [&](int64_t line_begin, int64_t line_end, int) {
    std::vector<int64_t> idx(a_in.ndim(), 0);
    std::vector<cd> buf(static_cast<size_t>(n));
    for (int64_t line = line_begin; line < line_end; ++line) {
        int64_t p = line;
        std::vector<int64_t> lidx(line_shape.size(), 0);
        for (int64_t i = static_cast<int64_t>(line_shape.size()) - 1; i >= 0;
             --i) {
            int64_t d = line_shape[static_cast<size_t>(i)];
            lidx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        size_t li = 0;
        for (size_t i = 0; i < a_in.ndim(); ++i)
            idx[i] = static_cast<int64_t>(i) == ax ? 0 : lidx[li++];
        for (int64_t k = 0; k < n; ++k) {
            if (k < in_len) {
                idx[static_cast<size_t>(ax)] = k;
                if constexpr (detail::is_complex<T>::value) {
                    buf[static_cast<size_t>(k)] =
                        static_cast<cd>(a_in(idx));
                } else {
                    buf[static_cast<size_t>(k)] =
                        cd(static_cast<double>(a_in(idx)), 0.0);
                }
            } else {
                buf[static_cast<size_t>(k)] = cd(0, 0);
            }
        }
        transform(buf, inverse);
        for (int64_t k = 0; k < n; ++k) {
            idx[static_cast<size_t>(ax)] = k;
            out(idx) = buf[static_cast<size_t>(k)] * scale;
        }
    }
        });
    return out;
}

}  // namespace detail_fft

template <typename T>
ndarray<std::complex<double>> fft(const ndarray<T>& a, int64_t n = -1,
                                  int64_t axis = -1,
                                  Norm norm = Norm::Backward) {
    return detail_fft::fft_axis(a, n, axis, false, norm);
}
template <typename T>
ndarray<std::complex<double>> ifft(const ndarray<T>& a, int64_t n = -1,
                                   int64_t axis = -1,
                                   Norm norm = Norm::Backward) {
    return detail_fft::fft_axis(a, n, axis, true, norm);
}

// Real-input FFT: returns the non-redundant half, length n/2 + 1.
// (Computed via the full transform then sliced — correct, not the
// half-speed packed algorithm; noted in README.)
template <typename T>
ndarray<std::complex<double>> rfft(const ndarray<T>& a, int64_t n = -1,
                                   int64_t axis = -1,
                                   Norm norm = Norm::Backward) {
    static_assert(!detail::is_complex<T>::value,
                  "rfft: input must be real; use fft for complex input");
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "rfft");
    int64_t len = n < 0 ? a.shape()[static_cast<size_t>(ax)] : n;
    if (len % 2 != 0 || len < 2) {
        auto full = fft(a, len, axis, norm);
        return full.slice(ax, 0, len / 2 + 1).copy();
    }
    // Packed real FFT: even/odd samples form one half-size complex FFT.
    auto moved = moveaxis(a, ax, -1).copy();
    int64_t in_len = moved.shape(moved.ndim() - 1);
    int64_t lines = moved.size() / in_len;
    int64_t half = len / 2;
    Shape out_shape = moved.shape();
    out_shape[out_shape.size() - 1] = half + 1;
    auto out = ndarray<std::complex<double>>::uninitialized(out_shape);
    double scale = detail_fft::norm_scale(len, false, norm);
    int64_t lines_per_thread =
        std::max<int64_t>(1, (int64_t{1} << 18) / std::max<int64_t>(len, 1));
    detail::parallel_for(
        lines, lines_per_thread,
        [&](int64_t line_begin, int64_t line_end, int) {
            std::vector<std::complex<double>> z(
                static_cast<size_t>(half));
            for (int64_t line = line_begin; line < line_end; ++line) {
                const T* src = moved.data() + line * in_len;
                auto sample = [&](int64_t i) -> double {
                    return i < in_len ? static_cast<double>(src[i]) : 0.0;
                };
                for (int64_t k = 0; k < half; ++k)
                    z[static_cast<size_t>(k)] =
                        std::complex<double>(sample(2 * k),
                                             sample(2 * k + 1));
                detail_fft::transform(z, false);
                std::complex<double>* dst =
                    out.data() + line * (half + 1);
                for (int64_t k = 0; k <= half; ++k) {
                    std::complex<double> zk =
                        z[static_cast<size_t>(k % half)];
                    std::complex<double> zmk =
                        std::conj(z[static_cast<size_t>((half - k) % half)]);
                    std::complex<double> even = 0.5 * (zk + zmk);
                    std::complex<double> odd =
                        std::complex<double>(0, -0.5) * (zk - zmk);
                    double ang = -2.0 * detail_fft::kPi *
                                 static_cast<double>(k) /
                                 static_cast<double>(len);
                    std::complex<double> w(std::cos(ang), std::sin(ang));
                    dst[k] = (even + w * odd) * scale;
                }
            }
        });
    return moveaxis(out, -1, ax).copy();
}

// Inverse of rfft. n is the original signal length; needed to tell even
// from odd (defaults to 2*(m-1), NumPy's assumption).
template <typename T>
ndarray<double> irfft(const ndarray<T>& a, int64_t n = -1,
                      int64_t axis = -1, Norm norm = Norm::Backward) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "irfft");
    int64_t m = a.shape()[static_cast<size_t>(ax)];
    if (n < 0) n = 2 * (m - 1);
    if (n / 2 + 1 != m)
        detail::fail("irfft: input length does not match n");
    Shape full_shape = a.shape();
    full_shape[static_cast<size_t>(ax)] = n;
    auto full = ndarray<std::complex<double>>::uninitialized(full_shape);
    std::vector<int64_t> idx(a.ndim(), 0);
    for (int64_t pos = 0; pos < full.size(); ++pos) {
        int64_t p = pos;
        for (int64_t i = static_cast<int64_t>(full_shape.size()) - 1; i >= 0;
             --i) {
            int64_t d = full_shape[static_cast<size_t>(i)];
            idx[static_cast<size_t>(i)] = d == 0 ? 0 : p % d;
            p = d == 0 ? 0 : p / d;
        }
        int64_t k = idx[static_cast<size_t>(ax)];
        if (k < m) {
            if constexpr (detail::is_complex<T>::value) {
                full.flat(pos) = static_cast<std::complex<double>>(a(idx));
            } else {
                full.flat(pos) =
                    std::complex<double>(static_cast<double>(a(idx)), 0.0);
            }
        } else {
            std::vector<int64_t> mirror = idx;
            mirror[static_cast<size_t>(ax)] = n - k;
            if constexpr (detail::is_complex<T>::value) {
                full.flat(pos) = std::conj(
                    static_cast<std::complex<double>>(a(mirror)));
            } else {
                full.flat(pos) = std::complex<double>(
                    static_cast<double>(a(mirror)), 0.0);
            }
        }
    }
    auto back = ifft(full, n, axis, norm);
    return real(back);
}

template <typename T>
ndarray<std::complex<double>> fft2(const ndarray<T>& a,
                                   Norm norm = Norm::Backward) {
    if (a.ndim() < 2) detail::fail("fft2: input must be at least 2-d");
    auto tmp = fft(a, -1, -1, norm);
    return fft(tmp, -1, -2, norm);
}
template <typename T>
ndarray<std::complex<double>> ifft2(const ndarray<T>& a,
                                    Norm norm = Norm::Backward) {
    if (a.ndim() < 2) detail::fail("ifft2: input must be at least 2-d");
    auto tmp = ifft(a, -1, -1, norm);
    return ifft(tmp, -1, -2, norm);
}

// Shift zero-frequency component to the center (all axes, or one axis).
template <typename T>
ndarray<T> fftshift(const ndarray<T>& a, int64_t axis) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "fftshift");
    return roll(a, a.shape()[static_cast<size_t>(ax)] / 2, ax);
}
template <typename T>
ndarray<T> fftshift(const ndarray<T>& a) {
    ndarray<T> out = a.copy();
    for (size_t ax = 0; ax < a.ndim(); ++ax)
        out = fftshift(out, static_cast<int64_t>(ax));
    return out;
}
template <typename T>
ndarray<T> ifftshift(const ndarray<T>& a, int64_t axis) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "ifftshift");
    return roll(a, -(a.shape()[static_cast<size_t>(ax)] / 2), ax);
}
template <typename T>
ndarray<T> ifftshift(const ndarray<T>& a) {
    ndarray<T> out = a.copy();
    for (size_t ax = 0; ax < a.ndim(); ++ax)
        out = ifftshift(out, static_cast<int64_t>(ax));
    return out;
}

// Sample frequencies — np.fft.fftfreq / rfftfreq. d = sample spacing.
inline ndarray<double> fftfreq(int64_t n, double d = 1.0) {
    if (n <= 0) detail::fail("fftfreq: n must be positive");
    auto out = ndarray<double>::uninitialized(Shape{n});
    double scale = 1.0 / (static_cast<double>(n) * d);
    int64_t half = (n - 1) / 2;
    for (int64_t i = 0; i < n; ++i)
        out.flat(i) = static_cast<double>(i <= half ? i : i - n) * scale;
    return out;
}
inline ndarray<double> rfftfreq(int64_t n, double d = 1.0) {
    if (n <= 0) detail::fail("rfftfreq: n must be positive");
    int64_t m = n / 2 + 1;
    auto out = ndarray<double>::uninitialized(Shape{m});
    double scale = 1.0 / (static_cast<double>(n) * d);
    for (int64_t i = 0; i < m; ++i)
        out.flat(i) = static_cast<double>(i) * scale;
    return out;
}

}  // namespace fft

// ---- .npy file I/O (NumPy-compatible) --------------------------------------
// Writes .npy format 1.0, C order, little-endian. Files written here load
// in NumPy with np.load(), and np.save() files load here (C or Fortran
// order, little- or big-endian payloads).
namespace detail {
template <typename T>
std::string npy_descr() {
    if constexpr (std::is_same<T, double>::value) return "<f8";
    else if constexpr (std::is_same<T, float>::value) return "<f4";
    else if constexpr (std::is_same<T, int64_t>::value) return "<i8";
    else if constexpr (std::is_same<T, int32_t>::value) return "<i4";
    else if constexpr (std::is_same<T, int16_t>::value) return "<i2";
    else if constexpr (std::is_same<T, int8_t>::value) return "|i1";
    else if constexpr (std::is_same<T, uint64_t>::value) return "<u8";
    else if constexpr (std::is_same<T, uint32_t>::value) return "<u4";
    else if constexpr (std::is_same<T, uint16_t>::value) return "<u2";
    else if constexpr (std::is_same<T, uint8_t>::value) return "|u1";
    else if constexpr (std::is_same<T, std::complex<double>>::value)
        return "<c16";
    else if constexpr (std::is_same<T, std::complex<float>>::value)
        return "<c8";
    else fail("save_npy: unsupported element type");
}
}  // namespace detail

template <typename T>
void save_npy(const std::string& path, const ndarray<T>& a_in) {
    ndarray<T> a = a_in.is_contiguous() ? a_in : a_in.copy();
    std::ostringstream header;
    header << "{'descr': '" << detail::npy_descr<T>()
           << "', 'fortran_order': False, 'shape': "
           << detail::shape_str(a.shape()) << ", }";
    std::string h = header.str();
    // Magic(6) + version(2) + header-length(2) + header must align to 64.
    size_t total = 10 + h.size() + 1;
    size_t pad = (64 - (total % 64)) % 64;
    h.append(pad, ' ');
    h.push_back('\n');
    std::ofstream out(path, std::ios::binary);
    if (!out) detail::fail("save_npy: cannot open " + path);
    const char magic[] = "\x93NUMPY\x01\x00";
    out.write(magic, 8);
    uint16_t hlen = static_cast<uint16_t>(h.size());
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(h.data(), static_cast<std::streamsize>(h.size()));
    out.write(reinterpret_cast<const char*>(a.data()),
              static_cast<std::streamsize>(a.size() * sizeof(T)));
    if (!out) detail::fail("save_npy: write failed for " + path);
}

template <typename T>
ndarray<T> load_npy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) detail::fail("load_npy: cannot open " + path);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    if (bytes.size() < 10 || std::memcmp(bytes.data(), "\x93NUMPY", 6) != 0)
        detail::fail("load_npy: " + path + " is not a .npy file");
    uint8_t major = static_cast<uint8_t>(bytes[6]);
    size_t header_len = 0, data_offset = 0;
    if (major == 1) {
        uint16_t v;
        std::memcpy(&v, bytes.data() + 8, 2);
        header_len = v;
        data_offset = 10 + header_len;
    } else if (major == 2 || major == 3) {
        uint32_t v;
        std::memcpy(&v, bytes.data() + 8, 4);
        header_len = v;
        data_offset = 12 + header_len;
    } else {
        detail::fail("load_npy: unsupported .npy version " +
                     std::to_string(major));
    }
    if (bytes.size() < data_offset)
        detail::fail("load_npy: truncated header in " + path);
    std::string header(bytes.data() + (data_offset - header_len), header_len);

    auto extract = [&](const std::string& key) -> std::string {
        size_t pos = header.find(key);
        if (pos == std::string::npos)
            detail::fail("load_npy: header missing " + key);
        return header.substr(pos);
    };
    std::string descr_part = extract("'descr'");
    size_t q1 = descr_part.find('\'', descr_part.find(':'));
    size_t q2 = descr_part.find('\'', q1 + 1);
    std::string descr = descr_part.substr(q1 + 1, q2 - q1 - 1);
    std::string expected = detail::npy_descr<T>();
    bool big_endian = !descr.empty() && descr[0] == '>';
    std::string descr_norm = descr;
    if (!descr_norm.empty() &&
        (descr_norm[0] == '>' || descr_norm[0] == '=')) {
        descr_norm[0] = expected[0];
    }
    if (descr_norm != expected)
        detail::fail("load_npy: file dtype is " + descr +
                     " but load_npy was called for " + expected +
                     "; call load_npy with the matching C++ type");
    bool fortran = extract("'fortran_order'").find("True") <
                   extract("'fortran_order'").find(',');
    std::string shape_part = extract("'shape'");
    size_t p1 = shape_part.find('(');
    size_t p2 = shape_part.find(')', p1);
    Shape shape;
    {
        std::stringstream ss(shape_part.substr(p1 + 1, p2 - p1 - 1));
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            size_t b = tok.find_first_not_of(" \t");
            if (b == std::string::npos) continue;
            shape.push_back(std::stoll(tok.substr(b)));
        }
    }
    auto out = ndarray<T>::uninitialized(shape);
    size_t need = static_cast<size_t>(out.size()) * sizeof(T);
    if (bytes.size() - data_offset < need)
        detail::fail("load_npy: truncated data in " + path);
    std::vector<T> raw(static_cast<size_t>(out.size()));
    std::memcpy(raw.data(), bytes.data() + data_offset, need);
    if (big_endian && sizeof(T) > 1) {
        for (T& v : raw) {
            char* p = reinterpret_cast<char*>(&v);
            std::reverse(p, p + sizeof(T));
        }
    }
    if (!fortran) {
        std::copy(raw.begin(), raw.end(), out.data());
    } else {
        std::vector<int64_t> idx(shape.size(), 0);
        for (int64_t pos = 0; pos < out.size(); ++pos) {
            int64_t p = pos;
            for (size_t ax = 0; ax < shape.size(); ++ax) {
                idx[ax] = shape[ax] == 0 ? 0 : p % shape[ax];
                p = shape[ax] == 0 ? 0 : p / shape[ax];
            }
            out(idx) = raw[static_cast<size_t>(pos)];
        }
    }
    return out;
}

// ---- text I/O -------------------------------------------------------------
template <typename T>
void savetxt(const std::string& path, const ndarray<T>& a,
             const std::string& delimiter = " ") {
    if (a.ndim() > 2) detail::fail("savetxt: only 1-d and 2-d in v0.1");
    std::ofstream out(path);
    if (!out) detail::fail("savetxt: cannot open " + path);
    out << std::setprecision(17);
    if (a.ndim() <= 1) {
        for (int64_t i = 0; i < a.size(); ++i)
            out << static_cast<double>(a.flat(i)) << "\n";
    } else {
        for (int64_t i = 0; i < a.shape()[0]; ++i) {
            for (int64_t j = 0; j < a.shape()[1]; ++j) {
                if (j) out << delimiter;
                out << static_cast<double>(a(i, j));
            }
            out << "\n";
        }
    }
}

inline ndarray<double> loadtxt(const std::string& path,
                               char delimiter = ' ') {
    std::ifstream in(path);
    if (!in) detail::fail("loadtxt: cannot open " + path);
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::replace(line.begin(), line.end(), delimiter, ' ');
        std::stringstream ss(line);
        std::vector<double> row;
        double v;
        while (ss >> v) row.push_back(v);
        if (!row.empty()) rows.push_back(std::move(row));
    }
    if (rows.empty()) return ndarray<double>(Shape{0});
    size_t cols = rows[0].size();
    for (const auto& r : rows)
        if (r.size() != cols) detail::fail("loadtxt: ragged rows in " + path);
    ndarray<double> out(
        Shape{static_cast<int64_t>(rows.size()), static_cast<int64_t>(cols)});
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t j = 0; j < cols; ++j)
            out(static_cast<int64_t>(i), static_cast<int64_t>(j)) = rows[i][j];
    return out;
}


// ============================================================
// v0.3 — BUILD IT ALL. Manipulation, statistics, signal, windows,
// distributions. Same rule: everything functions, built-in.
// ============================================================

// ---- manipulation ----
template <typename T>
ndarray<T> swapaxes(const ndarray<T>& a, int64_t ax1, int64_t ax2) {
    std::vector<int64_t> perm(a.ndim());
    std::iota(perm.begin(), perm.end(), int64_t{0});
    int64_t i = detail::normalize_axis(ax1, a.ndim(), "swapaxes");
    int64_t j = detail::normalize_axis(ax2, a.ndim(), "swapaxes");
    std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
    return a.transpose(perm);
}

template <typename T>
ndarray<T> moveaxis(const ndarray<T>& a, int64_t source, int64_t dest) {
    int64_t s = detail::normalize_axis(source, a.ndim(), "moveaxis");
    int64_t d = detail::normalize_axis(dest, a.ndim(), "moveaxis");
    std::vector<int64_t> perm;
    for (int64_t i = 0; i < static_cast<int64_t>(a.ndim()); ++i)
        if (i != s) perm.push_back(i);
    perm.insert(perm.begin() + d, s);
    return a.transpose(perm);
}

template <typename T>
ndarray<T> atleast_1d(const ndarray<T>& a) {
    return a.ndim() == 0 ? a.reshape({1}) : a;
}
template <typename T>
ndarray<T> atleast_2d(const ndarray<T>& a) {
    if (a.ndim() == 0) return a.reshape({1, 1});
    if (a.ndim() == 1) return a.reshape({1, a.size()});
    return a;
}
template <typename T>
ndarray<T> atleast_3d(const ndarray<T>& a) {
    if (a.ndim() == 0) return a.reshape({1, 1, 1});
    if (a.ndim() == 1) return a.reshape({1, a.size(), 1});
    if (a.ndim() == 2) return a.reshape({a.shape(0), a.shape(1), 1});
    return a;
}

template <typename T>
ndarray<T> broadcast_to(const ndarray<T>& a, Shape shape) {
    // Materialized copy (NumPy returns a read-only view; a copy always works).
    ndarray<T> ones_arr = ones<double>(shape);
    auto r = (a.template astype<double>() + ones_arr * 0.0);
    return r.template astype<T>();
}

template <typename T>
ndarray<T> tile(const ndarray<T>& a, std::vector<int64_t> reps) {
    if (reps.size() < a.ndim())
        reps.insert(reps.begin(), a.ndim() - reps.size(), 1);
    ndarray<T> cur = a;
    while (cur.ndim() < reps.size()) cur = cur.reshape([&] {
        Shape s{1};
        s.insert(s.end(), cur.shape().begin(), cur.shape().end());
        return s;
    }());
    for (size_t ax = 0; ax < reps.size(); ++ax) {
        if (reps[ax] == 1) continue;
        std::vector<ndarray<T>> parts(
            static_cast<size_t>(reps[ax]), cur);
        cur = concatenate(parts, static_cast<int64_t>(ax));
    }
    return cur.copy();
}

template <typename T>
ndarray<T> repeat(const ndarray<T>& a, int64_t repeats, int64_t axis = -1) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "repeat");
    int64_t dim = a.shape(ax);
    auto idx = ndarray<int64_t>::uninitialized({dim * repeats});
    for (int64_t i = 0; i < dim * repeats; ++i) idx(i) = i / repeats;
    return take(a, idx, ax);
}

enum class PadMode { Constant, Edge, Reflect, Wrap };

template <typename T>
ndarray<T> pad(const ndarray<T>& a,
               std::vector<std::pair<int64_t, int64_t>> widths,
               PadMode mode = PadMode::Constant, T constant = T{}) {
    if (widths.size() != a.ndim())
        detail::fail("pad: widths must match ndim");
    if (mode == PadMode::Constant) {
        ndarray<T> cur = a.copy();
        for (size_t ax = 0; ax < widths.size(); ++ax) {
            auto block = [&](int64_t count) {
                Shape bs = cur.shape();
                bs[ax] = count;
                return full<T>(bs, constant);
            };
            std::vector<ndarray<T>> parts;
            if (widths[ax].first > 0) parts.push_back(block(widths[ax].first));
            parts.push_back(cur);
            if (widths[ax].second > 0)
                parts.push_back(block(widths[ax].second));
            cur = concatenate(parts, static_cast<int64_t>(ax));
        }
        return cur;
    }
    Shape out_shape(a.ndim());
    for (size_t i = 0; i < a.ndim(); ++i)
        out_shape[i] = a.shape()[i] + widths[i].first + widths[i].second;
    auto out = ndarray<T>::uninitialized(out_shape);
    auto ac = a.copy();
    std::vector<int64_t> idx(out.ndim(), 0), src_idx(out.ndim(), 0);
    for (int64_t flat = 0; flat < out.size(); ++flat) {
        int64_t rem = flat;
        for (int64_t d = static_cast<int64_t>(out.ndim()) - 1; d >= 0; --d) {
            idx[static_cast<size_t>(d)] =
                rem % out_shape[static_cast<size_t>(d)];
            rem /= out_shape[static_cast<size_t>(d)];
        }
        bool is_const = false;
        for (size_t d = 0; d < out.ndim(); ++d) {
            int64_t dim = a.shape()[d];
            int64_t p = idx[d] - widths[d].first;
            if (p < 0 || p >= dim) {
                switch (mode) {
                    case PadMode::Constant: is_const = true; p = 0; break;
                    case PadMode::Edge:
                        p = std::max<int64_t>(0, std::min(p, dim - 1));
                        break;
                    case PadMode::Wrap:
                        p = ((p % dim) + dim) % dim;
                        break;
                    case PadMode::Reflect: {
                        if (dim == 1) { p = 0; break; }
                        int64_t period = 2 * (dim - 1);
                        p = ((p % period) + period) % period;
                        if (p >= dim) p = period - p;
                        break;
                    }
                }
            }
            src_idx[d] = p;
        }
        out(idx) = is_const ? constant : ac(src_idx);
    }
    return out;
}

template <typename T>
std::vector<ndarray<T>> split(const ndarray<T>& a, int64_t sections,
                              int64_t axis = 0) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "split");
    int64_t dim = a.shape(ax);
    if (dim % sections != 0)
        detail::fail("split: dimension not divisible by sections");
    std::vector<ndarray<T>> out;
    int64_t step = dim / sections;
    for (int64_t i = 0; i < sections; ++i)
        out.push_back(a.slice(ax, i * step, (i + 1) * step, 1).copy());
    return out;
}

template <typename T>
std::vector<ndarray<T>> array_split(const ndarray<T>& a, int64_t sections,
                                    int64_t axis = 0) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "array_split");
    int64_t dim = a.shape(ax);
    int64_t base = dim / sections, extra = dim % sections;
    std::vector<ndarray<T>> out;
    int64_t start = 0;
    for (int64_t i = 0; i < sections; ++i) {
        int64_t len = base + (i < extra ? 1 : 0);
        out.push_back(a.slice(ax, start, start + len, 1).copy());
        start += len;
    }
    return out;
}

template <typename T>
ndarray<T> fliplr(const ndarray<T>& a) { return flip(a, 1); }
template <typename T>
ndarray<T> flipud(const ndarray<T>& a) { return flip(a, 0); }

template <typename T>
ndarray<T> rot90(const ndarray<T>& a, int64_t k = 1) {
    k = ((k % 4) + 4) % 4;
    ndarray<T> cur = a;
    for (int64_t i = 0; i < k; ++i) cur = flip(cur.transpose(), 0).copy();
    return cur;
}

inline ndarray<double> logspace(double start, double stop, int64_t num = 50,
                               double base = 10.0) {
    auto e = linspace(start, stop, num);
    return pow(full(e.shape(), base), e);
}

inline ndarray<double> geomspace(double start, double stop, int64_t num = 50) {
    if (start == 0 || stop == 0 || (start < 0) != (stop < 0))
        detail::fail("geomspace: start/stop must be same-sign nonzero");
    double sign = start < 0 ? -1.0 : 1.0;
    auto e = linspace(std::log(std::fabs(start)), std::log(std::fabs(stop)),
                      num);
    return exp(e) * sign;
}

// ---- statistics ----
template <typename T>
double median(const ndarray<T>& a) {
    auto s = sort(a.ravel().copy());
    int64_t n = s.size();
    if (n == 0) detail::fail("median: empty array");
    if (n % 2) return static_cast<double>(s(n / 2));
    return (static_cast<double>(s(n / 2 - 1)) +
            static_cast<double>(s(n / 2))) / 2.0;
}

template <typename T>
double percentile(const ndarray<T>& a, double q) {
    // q in [0,100], linear interpolation (NumPy default).
    auto s = sort(a.ravel().copy());
    int64_t n = s.size();
    if (n == 0) detail::fail("percentile: empty array");
    double pos = (q / 100.0) * static_cast<double>(n - 1);
    int64_t lo = static_cast<int64_t>(std::floor(pos));
    int64_t hi = std::min(lo + 1, n - 1);
    double frac = pos - static_cast<double>(lo);
    return static_cast<double>(s(lo)) * (1 - frac) +
           static_cast<double>(s(hi)) * frac;
}

template <typename T>
double quantile(const ndarray<T>& a, double q) {
    return percentile(a, q * 100.0);
}

template <typename T>
auto ptp(const ndarray<T>& a) { return a.max() - a.min(); }

template <typename T>
std::pair<ndarray<int64_t>, ndarray<double>> histogram(
    const ndarray<T>& a, int64_t bins = 10) {
    double lo = static_cast<double>(a.min());
    double hi = static_cast<double>(a.max());
    if (lo == hi) { lo -= 0.5; hi += 0.5; }
    auto edges = linspace(lo, hi, bins + 1);
    auto counts = zeros<int64_t>(Shape{bins});
    auto flat = a.ravel();
    double width = (hi - lo) / static_cast<double>(bins);
    for (int64_t i = 0; i < flat.size(); ++i) {
        double v = static_cast<double>(flat(i));
        int64_t b = static_cast<int64_t>((v - lo) / width);
        if (b >= bins) b = bins - 1;
        if (b < 0) b = 0;
        counts(b) += 1;
    }
    return {counts, edges};
}

inline ndarray<int64_t> bincount(const ndarray<int64_t>& a,
                                 int64_t minlength = 0) {
    int64_t mx = a.size() ? a.max() : -1;
    int64_t n = std::max(minlength, mx + 1);
    auto out = zeros<int64_t>(Shape{n});
    auto flat = a.ravel();
    for (int64_t i = 0; i < flat.size(); ++i) {
        if (flat(i) < 0) detail::fail("bincount: negative value");
        out(flat(i)) += 1;
    }
    return out;
}

template <typename T>
double average(const ndarray<T>& a, const ndarray<double>& weights) {
    auto af = a.ravel().template astype<double>();
    auto wf = weights.ravel();
    if (af.size() != wf.size()) detail::fail("average: shape mismatch");
    return (af * wf).sum() / wf.sum();
}

inline ndarray<double> cov(const ndarray<double>& m, bool rowvar = true,
                           int64_t ddof = 1) {
    ndarray<double> x = rowvar ? m : m.T().copy();
    if (x.ndim() == 1) x = x.reshape({1, x.size()});
    int64_t rows = x.shape(0), cols = x.shape(1);
    auto means = x.mean(1).reshape({rows, 1});
    auto centered = x - broadcast_to(means, x.shape());
    return matmul(centered, centered.T()) /
           static_cast<double>(cols - ddof);
}

inline ndarray<double> corrcoef(const ndarray<double>& m, bool rowvar = true) {
    auto c = cov(m, rowvar, 1);
    int64_t n = c.shape(0);
    auto out = ndarray<double>::uninitialized(c.shape());
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j)
            out(i, j) = c(i, j) / std::sqrt(c(i, i) * c(j, j));
    return out;
}

// ---- signal ----
template <typename T>
ndarray<double> gradient(const ndarray<T>& a, double spacing = 1.0) {
    if (a.ndim() != 1) detail::fail("gradient: 1-d only in this form");
    int64_t n = a.size();
    auto out = ndarray<double>::uninitialized({n});
    auto af = a.template astype<double>();
    if (n == 1) { out(0) = 0; return out; }
    out(0) = (af(1) - af(0)) / spacing;
    out(n - 1) = (af(n - 1) - af(n - 2)) / spacing;
    for (int64_t i = 1; i < n - 1; ++i)
        out(i) = (af(i + 1) - af(i - 1)) / (2 * spacing);
    return out;
}

inline ndarray<double> interp(const ndarray<double>& x,
                              const ndarray<double>& xp,
                              const ndarray<double>& fp) {
    auto out = ndarray<double>::uninitialized(x.shape());
    auto xf = x.ravel();
    auto of = out.ravel();
    for (int64_t i = 0; i < xf.size(); ++i) {
        double v = xf(i);
        if (v <= xp(0)) { of(i) = fp(0); continue; }
        if (v >= xp(xp.size() - 1)) { of(i) = fp(fp.size() - 1); continue; }
        int64_t lo = 0, hi = xp.size() - 1;
        while (hi - lo > 1) {
            int64_t mid = (lo + hi) / 2;
            if (xp(mid) <= v) lo = mid; else hi = mid;
        }
        double t = (v - xp(lo)) / (xp(hi) - xp(lo));
        of(i) = fp(lo) + t * (fp(hi) - fp(lo));
    }
    return out;
}

template <typename T>
double trapz(const ndarray<T>& y, double dx = 1.0) {
    auto yf = y.ravel().template astype<double>();
    double s = yf.sum() - 0.5 * (yf(0) + yf(yf.size() - 1));
    return s * dx;
}

enum class ConvMode { Full, Same, Valid };

template <typename T>
ndarray<double> convolve(const ndarray<T>& a, const ndarray<T>& v,
                         ConvMode mode = ConvMode::Full) {
    auto af = a.ravel().template astype<double>();
    auto vf = v.ravel().template astype<double>();
    int64_t n = af.size(), m = vf.size();
    auto full = zeros<double>(Shape{n + m - 1});
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < m; ++j) full(i + j) += af(i) * vf(j);
    if (mode == ConvMode::Full) return full;
    if (mode == ConvMode::Valid) {
        int64_t len = std::max(n, m) - std::min(n, m) + 1;
        int64_t start = std::min(n, m) - 1;
        return full.slice(0, start, start + len, 1).copy();
    }
    int64_t start = (m - 1) / 2;
    return full.slice(0, start, start + n, 1).copy();
}

template <typename T>
ndarray<double> correlate(const ndarray<T>& a, const ndarray<T>& v,
                          ConvMode mode = ConvMode::Full) {
    return convolve(a, flip(v.ravel().copy(), 0), mode);
}

// ---- windows ----
inline ndarray<double> hanning(int64_t n) {
    if (n <= 1) return ones<double>(Shape{std::max<int64_t>(n, 0)});
    auto k = arange<double>(0, static_cast<double>(n));
    return 0.5 - 0.5 * cos(k * (2 * 3.14159265358979323846 / (n - 1)));
}
inline ndarray<double> hamming(int64_t n) {
    if (n <= 1) return ones<double>(Shape{std::max<int64_t>(n, 0)});
    auto k = arange<double>(0, static_cast<double>(n));
    return 0.54 - 0.46 * cos(k * (2 * 3.14159265358979323846 / (n - 1)));
}
inline ndarray<double> blackman(int64_t n) {
    if (n <= 1) return ones<double>(Shape{std::max<int64_t>(n, 0)});
    auto k = arange<double>(0, static_cast<double>(n));
    double w = 2 * 3.14159265358979323846 / (n - 1);
    return 0.42 - 0.5 * cos(k * w) + 0.08 * cos(k * (2 * w));
}
inline ndarray<double> bartlett(int64_t n) {
    if (n <= 1) return ones<double>(Shape{std::max<int64_t>(n, 0)});
    auto k = arange<double>(0, static_cast<double>(n));
    auto tri = 1.0 - abs((k - (n - 1) / 2.0) / ((n - 1) / 2.0));
    return tri;
}
inline ndarray<double> kaiser(int64_t n, double beta) {
    if (n <= 1) return ones<double>(Shape{std::max<int64_t>(n, 0)});
    auto i0 = [](double x) {
        double sum = 1.0, term = 1.0;
        for (int k = 1; k < 60; ++k) {
            term *= (x / 2) * (x / 2) / (static_cast<double>(k) * k);
            sum += term;
            if (term < 1e-15 * sum) break;
        }
        return sum;
    };
    auto out = ndarray<double>::uninitialized({n});
    double denom = i0(beta);
    for (int64_t k = 0; k < n; ++k) {
        double r = 2.0 * k / (n - 1) - 1.0;
        out(k) = i0(beta * std::sqrt(std::max(0.0, 1 - r * r))) / denom;
    }
    return out;
}

// ---- random distributions + Generator ----
class Generator {
  public:
    explicit Generator(uint64_t seed = 0) : rng_(seed) {}
    ndarray<double> uniform(Shape shape, double lo = 0.0, double hi = 1.0) {
        return fill(shape, [&] {
            return std::uniform_real_distribution<double>(lo, hi)(rng_);
        });
    }
    ndarray<double> normal(Shape shape, double mean = 0.0,
                           double stddev = 1.0) {
        return fill(shape, [&] {
            return std::normal_distribution<double>(mean, stddev)(rng_);
        });
    }
    ndarray<double> standard_normal(Shape shape) { return normal(shape); }
    ndarray<int64_t> integers(Shape shape, int64_t lo, int64_t hi) {
        auto out = ndarray<int64_t>::uninitialized(shape);
        std::uniform_int_distribution<int64_t> d(lo, hi - 1);
        auto f = out.ravel();
        for (int64_t i = 0; i < f.size(); ++i) f(i) = d(rng_);
        return out;
    }
    ndarray<double> exponential(Shape shape, double scale = 1.0) {
        return fill(shape, [&] {
            return std::exponential_distribution<double>(1.0 / scale)(rng_);
        });
    }
    ndarray<double> gamma(Shape shape, double k, double theta = 1.0) {
        return fill(shape, [&] {
            return std::gamma_distribution<double>(k, theta)(rng_);
        });
    }
    ndarray<double> beta(Shape shape, double a, double b) {
        return fill(shape, [&] {
            double x = std::gamma_distribution<double>(a, 1.0)(rng_);
            double y = std::gamma_distribution<double>(b, 1.0)(rng_);
            return x / (x + y);
        });
    }
    ndarray<double> chisquare(Shape shape, double df) {
        return gamma(shape, df / 2, 2.0);
    }
    ndarray<double> standard_t(Shape shape, double df) {
        return fill(shape, [&] {
            return std::student_t_distribution<double>(df)(rng_);
        });
    }
    ndarray<double> f(Shape shape, double dfnum, double dfden) {
        return fill(shape, [&] {
            return std::fisher_f_distribution<double>(dfnum, dfden)(rng_);
        });
    }
    ndarray<double> cauchy(Shape shape) {
        return fill(shape, [&] {
            return std::cauchy_distribution<double>()(rng_);
        });
    }
    ndarray<double> laplace(Shape shape, double loc = 0.0,
                            double scale = 1.0) {
        return fill(shape, [&] {
            double u = std::uniform_real_distribution<double>(-0.5, 0.5)(rng_);
            return loc - scale * std::copysign(1.0, u) *
                             std::log(1 - 2 * std::fabs(u));
        });
    }
    ndarray<double> logistic(Shape shape, double loc = 0.0,
                             double scale = 1.0) {
        return fill(shape, [&] {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
            return loc + scale * std::log(u / (1 - u));
        });
    }
    ndarray<double> weibull(Shape shape, double a) {
        return fill(shape, [&] {
            return std::weibull_distribution<double>(a, 1.0)(rng_);
        });
    }
    ndarray<double> triangular(Shape shape, double left, double mode,
                               double right) {
        return fill(shape, [&] {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
            double c = (mode - left) / (right - left);
            if (u < c)
                return left + std::sqrt(u * (right - left) * (mode - left));
            return right -
                   std::sqrt((1 - u) * (right - left) * (right - mode));
        });
    }
    ndarray<int64_t> poisson(Shape shape, double lam) {
        auto out = ndarray<int64_t>::uninitialized(shape);
        std::poisson_distribution<int64_t> d(lam);
        auto f = out.ravel();
        for (int64_t i = 0; i < f.size(); ++i) f(i) = d(rng_);
        return out;
    }
    ndarray<int64_t> binomial(Shape shape, int64_t n, double p) {
        auto out = ndarray<int64_t>::uninitialized(shape);
        std::binomial_distribution<int64_t> d(n, p);
        auto f = out.ravel();
        for (int64_t i = 0; i < f.size(); ++i) f(i) = d(rng_);
        return out;
    }
    ndarray<int64_t> geometric(Shape shape, double p) {
        auto out = ndarray<int64_t>::uninitialized(shape);
        std::geometric_distribution<int64_t> d(p);
        auto f = out.ravel();
        for (int64_t i = 0; i < f.size(); ++i) f(i) = d(rng_) + 1;
        return out;
    }
    template <typename T>
    ndarray<T> choice(const ndarray<T>& a, Shape shape, bool replace = true) {
        auto flat = a.ravel();
        auto out = ndarray<T>::uninitialized(shape);
        auto f = out.ravel();
        if (replace) {
            std::uniform_int_distribution<int64_t> d(0, flat.size() - 1);
            for (int64_t i = 0; i < f.size(); ++i) f(i) = flat(d(rng_));
        } else {
            if (f.size() > flat.size())
                detail::fail("choice: sample larger than population");
            auto idx = permutation(flat.size());
            for (int64_t i = 0; i < f.size(); ++i) f(i) = flat(idx(i));
        }
        return out;
    }
    ndarray<int64_t> permutation(int64_t n) {
        auto out = arange<int64_t>(0, n);
        shuffle_inplace(out);
        return out;
    }
    template <typename T>
    ndarray<T> permutation(const ndarray<T>& a) {
        auto flat = a.ravel().copy();
        auto idx = permutation(flat.size());
        return take(flat, idx, 0);
    }
    template <typename T>
    void shuffle_inplace(ndarray<T>& a) {
        auto f = a.ravel();
        for (int64_t i = f.size() - 1; i > 0; --i) {
            std::uniform_int_distribution<int64_t> d(0, i);
            std::swap(f(i), f(d(rng_)));
        }
    }

  private:
    template <typename F>
    ndarray<double> fill(Shape shape, F&& gen) {
        auto out = ndarray<double>::uninitialized(shape);
        auto f = out.ravel();
        for (int64_t i = 0; i < f.size(); ++i) f(i) = gen();
        return out;
    }
    std::mt19937_64 rng_;
};



// ---- batched matmul + argsort(axis) ----
template <typename A, typename B>
ndarray<std::common_type_t<A, B>> matmul_batched(const ndarray<A>& a,
                                                 const ndarray<B>& b) {
    using R = std::common_type_t<A, B>;
    // Promote 1-d operands NumPy-style, remember to squeeze after.
    ndarray<R> ar = a.template astype<R>();
    ndarray<R> br = b.template astype<R>();
    bool a_was_1d = ar.ndim() == 1, b_was_1d = br.ndim() == 1;
    if (a_was_1d) ar = ar.reshape({1, ar.size()});
    if (b_was_1d) br = br.reshape({br.size(), 1});
    int64_t m = ar.shape(ar.ndim() - 2), k = ar.shape(ar.ndim() - 1);
    int64_t k2 = br.shape(br.ndim() - 2), n = br.shape(br.ndim() - 1);
    if (k != k2) detail::fail("matmul: inner dimensions do not match");
    Shape a_batch(ar.shape().begin(), ar.shape().end() - 2);
    Shape b_batch(br.shape().begin(), br.shape().end() - 2);
    Shape batch = detail::broadcast_shape(a_batch, b_batch);
    Shape out_shape = batch;
    out_shape.push_back(m);
    out_shape.push_back(n);
    auto out = ndarray<R>::uninitialized(out_shape);
    int64_t batch_total = detail::numel(batch);
    auto pick = [&](const ndarray<R>& x, const Shape& x_batch,
                    const std::vector<int64_t>& batch_idx) {
        ndarray<R> cur = x;
        int64_t offset = static_cast<int64_t>(batch.size()) -
                         static_cast<int64_t>(x_batch.size());
        for (size_t d = 0; d < x_batch.size(); ++d) {
            int64_t idx = x_batch[d] == 1
                              ? 0
                              : batch_idx[static_cast<size_t>(offset) + d];
            cur = cur.select(0, idx);
        }
        return cur;
    };
    for (int64_t flat = 0; flat < batch_total; ++flat) {
        std::vector<int64_t> batch_idx(batch.size(), 0);
        int64_t rem = flat;
        for (int64_t d = static_cast<int64_t>(batch.size()) - 1; d >= 0; --d) {
            batch_idx[static_cast<size_t>(d)] =
                rem % batch[static_cast<size_t>(d)];
            rem /= batch[static_cast<size_t>(d)];
        }
        auto prod = detail::matmul2d<R>(pick(ar, a_batch, batch_idx),
                                        pick(br, b_batch, batch_idx));
        ndarray<R> dst = out;
        for (size_t d = 0; d < batch.size(); ++d)
            dst = dst.select(0, batch_idx[d]);
        auto pf = prod.ravel();
        auto df = dst.ravel();
        for (int64_t i = 0; i < pf.size(); ++i) df(i) = pf(i);
    }
    if (a_was_1d && b_was_1d && batch.empty())
        return out.reshape(Shape{});
    if (a_was_1d) {
        Shape s = batch;
        s.push_back(n);
        return out.reshape(s);
    }
    if (b_was_1d) {
        Shape s = batch;
        s.push_back(m);
        return out.reshape(s);
    }
    return out;
}

template <typename T>
ndarray<int64_t> argsort(const ndarray<T>& a, int64_t axis) {
    int64_t ax = detail::normalize_axis(axis, a.ndim(), "argsort");
    auto moved = moveaxis(a, ax, -1).copy();
    Shape out_shape = a.shape();
    auto out_moved = ndarray<int64_t>::uninitialized(moved.shape());
    int64_t dim = moved.shape(moved.ndim() - 1);
    int64_t lines = moved.size() / dim;
    for (int64_t line = 0; line < lines; ++line) {
        std::vector<int64_t> idx(static_cast<size_t>(dim));
        std::iota(idx.begin(), idx.end(), int64_t{0});
        const T* row = moved.data() + line * dim;
        std::stable_sort(idx.begin(), idx.end(),
                         [&](int64_t x, int64_t y) { return row[x] < row[y]; });
        std::copy(idx.begin(), idx.end(),
                  out_moved.data() + line * dim);
    }
    return moveaxis(out_moved, -1, ax).copy().reshape(out_shape);
}

template <typename T>
ndarray<int64_t> argpartition(const ndarray<T>& a, int64_t kth,
                              int64_t axis = -1) {
    auto idx = argsort(a, axis);
    (void)kth;  // full sort is a valid partition ordering
    return idx;
}

// ---- full linear algebra ----
namespace linalg {

struct CholeskyResult { ndarray<double> L; };
struct QRResult { ndarray<double> Q, R; };
struct SVDResult { ndarray<double> U, s, Vt; };
struct EighResult { ndarray<double> values, vectors; };
struct EigResult {
    ndarray<std::complex<double>> values, vectors;
};
struct LstsqResult {
    ndarray<double> x;
    double residual = 0;
    int64_t rank = 0;
};

template <typename A>
ndarray<double> cholesky(const ndarray<A>& a_in) {
    auto a = a_in.template astype<double>().copy();
    int64_t n = a.shape(0);
    if (a.ndim() != 2 || a.shape(1) != n)
        detail::fail("cholesky: square matrix required");
    auto L = zeros<double>(Shape{n, n});
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            double sum = a(i, j);
            for (int64_t k = 0; k < j; ++k) sum -= L(i, k) * L(j, k);
            if (i == j) {
                if (sum <= 0)
                    detail::fail("cholesky: matrix is not positive definite");
                L(i, j) = std::sqrt(sum);
            } else {
                L(i, j) = sum / L(j, j);
            }
        }
    }
    return L;
}

template <typename A>
QRResult qr(const ndarray<A>& a_in) {
    auto R = a_in.template astype<double>().copy();
    int64_t m = R.shape(0), n = R.shape(1);
    int64_t k = std::min(m, n);
    auto Q = eye<double>(m);
    for (int64_t col = 0; col < k; ++col) {
        double normx = 0;
        for (int64_t i = col; i < m; ++i) normx += R(i, col) * R(i, col);
        normx = std::sqrt(normx);
        if (normx == 0) continue;
        std::vector<double> v(static_cast<size_t>(m - col));
        for (int64_t i = col; i < m; ++i)
            v[static_cast<size_t>(i - col)] = R(i, col);
        v[0] += (R(col, col) >= 0 ? normx : -normx);
        double vnorm = 0;
        for (double x : v) vnorm += x * x;
        vnorm = std::sqrt(vnorm);
        for (double& x : v) x /= vnorm;
        // R = H R, Q = Q H
        for (int64_t j = col; j < n; ++j) {
            double dot = 0;
            for (int64_t i = col; i < m; ++i)
                dot += v[static_cast<size_t>(i - col)] * R(i, j);
            for (int64_t i = col; i < m; ++i)
                R(i, j) -= 2 * v[static_cast<size_t>(i - col)] * dot;
        }
        for (int64_t i = 0; i < m; ++i) {
            double dot = 0;
            for (int64_t j = col; j < m; ++j)
                dot += Q(i, j) * v[static_cast<size_t>(j - col)];
            for (int64_t j = col; j < m; ++j)
                Q(i, j) -= 2 * dot * v[static_cast<size_t>(j - col)];
        }
    }
    // Reduced form, NumPy default.
    auto Qr = Q.slice(1, 0, k, 1).copy();
    auto Rr = R.slice(0, 0, k, 1).copy();
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < i && j < n; ++j) Rr(i, j) = 0;
    return {Qr, Rr};
}

template <typename A>
SVDResult svd(const ndarray<A>& a_in) {
    auto a = a_in.template astype<double>().copy();
    int64_t m = a.shape(0), n = a.shape(1);
    bool transposed = m < n;
    ndarray<double> work = transposed ? a.T().copy() : a;
    int64_t mm = work.shape(0), nn = work.shape(1);  // mm >= nn
    auto V = eye<double>(nn);
    // One-sided Jacobi: orthogonalize columns of work.
    for (int sweep = 0; sweep < 100; ++sweep) {
        bool converged = true;
        for (int64_t p = 0; p < nn; ++p) {
            for (int64_t q = p + 1; q < nn; ++q) {
                double alpha = 0, beta = 0, gamma = 0;
                for (int64_t i = 0; i < mm; ++i) {
                    alpha += work(i, p) * work(i, p);
                    beta += work(i, q) * work(i, q);
                    gamma += work(i, p) * work(i, q);
                }
                if (std::fabs(gamma) <=
                    1e-15 * std::sqrt(alpha * beta) + 1e-300)
                    continue;
                converged = false;
                double zeta = (beta - alpha) / (2 * gamma);
                double t = std::copysign(1.0, zeta) /
                           (std::fabs(zeta) + std::sqrt(1 + zeta * zeta));
                double c = 1 / std::sqrt(1 + t * t);
                double s = c * t;
                for (int64_t i = 0; i < mm; ++i) {
                    double wp = work(i, p), wq = work(i, q);
                    work(i, p) = c * wp - s * wq;
                    work(i, q) = s * wp + c * wq;
                }
                for (int64_t i = 0; i < nn; ++i) {
                    double vp = V(i, p), vq = V(i, q);
                    V(i, p) = c * vp - s * vq;
                    V(i, q) = s * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }
    std::vector<double> sigma(static_cast<size_t>(nn));
    auto U = zeros<double>(Shape{mm, nn});
    for (int64_t j = 0; j < nn; ++j) {
        double norm = 0;
        for (int64_t i = 0; i < mm; ++i) norm += work(i, j) * work(i, j);
        sigma[static_cast<size_t>(j)] = std::sqrt(norm);
        if (sigma[static_cast<size_t>(j)] > 0)
            for (int64_t i = 0; i < mm; ++i)
                U(i, j) = work(i, j) / sigma[static_cast<size_t>(j)];
    }
    std::vector<int64_t> order(static_cast<size_t>(nn));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.begin(), order.end(), [&](int64_t x, int64_t y) {
        return sigma[static_cast<size_t>(x)] > sigma[static_cast<size_t>(y)];
    });
    auto s_out = ndarray<double>::uninitialized({nn});
    auto U_out = zeros<double>(Shape{mm, nn});
    auto V_out = zeros<double>(Shape{nn, nn});
    for (int64_t j = 0; j < nn; ++j) {
        int64_t src = order[static_cast<size_t>(j)];
        s_out(j) = sigma[static_cast<size_t>(src)];
        for (int64_t i = 0; i < mm; ++i) U_out(i, j) = U(i, src);
        for (int64_t i = 0; i < nn; ++i) V_out(i, j) = V(i, src);
    }
    // Orthonormally complete U where singular values are zero, so U is
    // always a valid orthonormal basis (NumPy guarantees this too).
    for (int64_t j = 0; j < nn; ++j) {
        double norm = 0;
        for (int64_t i = 0; i < mm; ++i) norm += U_out(i, j) * U_out(i, j);
        if (norm > 0.5) continue;
        for (int64_t cand = 0; cand < mm; ++cand) {
            std::vector<double> v(static_cast<size_t>(mm), 0.0);
            v[static_cast<size_t>(cand)] = 1.0;
            for (int64_t q = 0; q < nn; ++q) {
                if (q == j) continue;
                double dot = 0;
                for (int64_t i = 0; i < mm; ++i) dot += v[static_cast<size_t>(i)] * U_out(i, q);
                for (int64_t i = 0; i < mm; ++i) v[static_cast<size_t>(i)] -= dot * U_out(i, q);
            }
            double vn = 0;
            for (double x : v) vn += x * x;
            vn = std::sqrt(vn);
            if (vn > 1e-10) {
                for (int64_t i = 0; i < mm; ++i)
                    U_out(i, j) = v[static_cast<size_t>(i)] / vn;
                break;
            }
        }
    }
    if (!transposed) return {U_out, s_out, V_out.T().copy()};
    // a = (a^T)^T = V diag(s) U^T  =>  U_a = V_out, Vt_a = U_out^T
    return {V_out, s_out, U_out.T().copy()};
}

template <typename A>
EighResult eigh(const ndarray<A>& a_in) {
    auto a = a_in.template astype<double>().copy();
    int64_t n = a.shape(0);
    auto V = eye<double>(n);
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0;
        for (int64_t p = 0; p < n; ++p)
            for (int64_t q = p + 1; q < n; ++q) off += a(p, q) * a(p, q);
        if (off < 1e-30) break;
        for (int64_t p = 0; p < n; ++p) {
            for (int64_t q = p + 1; q < n; ++q) {
                if (std::fabs(a(p, q)) < 1e-300) continue;
                double theta = (a(q, q) - a(p, p)) / (2 * a(p, q));
                double t = std::copysign(1.0, theta) /
                           (std::fabs(theta) + std::sqrt(1 + theta * theta));
                double c = 1 / std::sqrt(1 + t * t);
                double s = c * t;
                for (int64_t i = 0; i < n; ++i) {
                    double aip = a(i, p), aiq = a(i, q);
                    a(i, p) = c * aip - s * aiq;
                    a(i, q) = s * aip + c * aiq;
                }
                for (int64_t i = 0; i < n; ++i) {
                    double api = a(p, i), aqi = a(q, i);
                    a(p, i) = c * api - s * aqi;
                    a(q, i) = s * api + c * aqi;
                }
                for (int64_t i = 0; i < n; ++i) {
                    double vip = V(i, p), viq = V(i, q);
                    V(i, p) = c * vip - s * viq;
                    V(i, q) = s * vip + c * viq;
                }
            }
        }
    }
    std::vector<int64_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.begin(), order.end(),
              [&](int64_t x, int64_t y) { return a(x, x) < a(y, y); });
    auto values = ndarray<double>::uninitialized({n});
    auto vectors = zeros<double>(Shape{n, n});
    for (int64_t j = 0; j < n; ++j) {
        values(j) = a(order[static_cast<size_t>(j)],
                      order[static_cast<size_t>(j)]);
        for (int64_t i = 0; i < n; ++i)
            vectors(i, j) = V(i, order[static_cast<size_t>(j)]);
    }
    return {values, vectors};
}

template <typename A>
EigResult eig(const ndarray<A>& a_in) {
    using cd = std::complex<double>;
    auto a0 = a_in.template astype<double>().copy();
    int64_t n = a0.shape(0);
    if (a0.ndim() != 2 || a0.shape(1) != n)
        detail::fail("eig: square matrix required");
    // Hessenberg reduction (real Householder), accumulate Q.
    auto H = a0;
    auto Q = eye<double>(n);
    for (int64_t col = 0; col + 2 < n; ++col) {
        double normx = 0;
        for (int64_t i = col + 1; i < n; ++i) normx += H(i, col) * H(i, col);
        normx = std::sqrt(normx);
        if (normx == 0) continue;
        int64_t len = n - col - 1;
        std::vector<double> v(static_cast<size_t>(len));
        for (int64_t i = 0; i < len; ++i) v[static_cast<size_t>(i)] =
            H(col + 1 + i, col);
        v[0] += (H(col + 1, col) >= 0 ? normx : -normx);
        double vnorm = 0;
        for (double x : v) vnorm += x * x;
        vnorm = std::sqrt(vnorm);
        for (double& x : v) x /= vnorm;
        for (int64_t j = col; j < n; ++j) {
            double dot = 0;
            for (int64_t i = 0; i < len; ++i)
                dot += v[static_cast<size_t>(i)] * H(col + 1 + i, j);
            for (int64_t i = 0; i < len; ++i)
                H(col + 1 + i, j) -= 2 * v[static_cast<size_t>(i)] * dot;
        }
        for (int64_t i = 0; i < n; ++i) {
            double dot = 0;
            for (int64_t j = 0; j < len; ++j)
                dot += H(i, col + 1 + j) * v[static_cast<size_t>(j)];
            for (int64_t j = 0; j < len; ++j)
                H(i, col + 1 + j) -= 2 * dot * v[static_cast<size_t>(j)];
            double qdot = 0;
            for (int64_t j = 0; j < len; ++j)
                qdot += Q(i, col + 1 + j) * v[static_cast<size_t>(j)];
            for (int64_t j = 0; j < len; ++j)
                Q(i, col + 1 + j) -= 2 * qdot * v[static_cast<size_t>(j)];
        }
    }
    // Complex QR iteration with Wilkinson shift + deflation.
    auto Hc = ndarray<cd>::uninitialized({n, n});
    auto Qc = ndarray<cd>::uninitialized({n, n});
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            Hc(i, j) = cd(H(i, j), 0);
            Qc(i, j) = cd(Q(i, j), 0);
        }
    int64_t active = n;
    int iterations = 0;
    while (active > 1 && iterations < 100 * n + 100) {
        ++iterations;
        // Deflate converged subdiagonals.
        for (int64_t i = 1; i < active; ++i) {
            double scale = std::abs(Hc(i - 1, i - 1)) + std::abs(Hc(i, i));
            if (std::abs(Hc(i, i - 1)) <= 1e-14 * (scale + 1e-300))
                Hc(i, i - 1) = 0;
        }
        if (Hc(active - 1, active - 2) == cd(0, 0)) { --active; continue; }
        // Wilkinson shift from trailing 2x2.
        cd a = Hc(active - 2, active - 2), b = Hc(active - 2, active - 1);
        cd c = Hc(active - 1, active - 2), d = Hc(active - 1, active - 1);
        cd tr = (a + d) / 2.0;
        cd disc = std::sqrt(tr * tr - (a * d - b * c));
        cd e1 = tr + disc, e2 = tr - disc;
        cd shift = std::abs(e1 - d) < std::abs(e2 - d) ? e1 : e2;
        if (iterations % 30 == 0) shift = d + cd(std::abs(c), 0);  // exceptional
        for (int64_t i = 0; i < active; ++i) Hc(i, i) -= shift;
        // QR of active block via Givens, apply RQ.
        std::vector<cd> cs(static_cast<size_t>(active - 1));
        std::vector<cd> ss(static_cast<size_t>(active - 1));
        for (int64_t i = 0; i + 1 < active; ++i) {
            cd x = Hc(i, i), y = Hc(i + 1, i);
            double r = std::sqrt(std::norm(x) + std::norm(y));
            if (r == 0) { cs[static_cast<size_t>(i)] = 1; ss[static_cast<size_t>(i)] = 0; continue; }
            cs[static_cast<size_t>(i)] = std::conj(x) / r;
            ss[static_cast<size_t>(i)] = std::conj(y) / r;
            for (int64_t j = i; j < n; ++j) {
                cd u = Hc(i, j), w = Hc(i + 1, j);
                Hc(i, j) = cs[static_cast<size_t>(i)] * u +
                           ss[static_cast<size_t>(i)] * w;
                Hc(i + 1, j) = -std::conj(ss[static_cast<size_t>(i)]) * u +
                               std::conj(cs[static_cast<size_t>(i)]) * w;
            }
        }
        for (int64_t i = 0; i + 1 < active; ++i) {
            for (int64_t row = 0; row < active; ++row) {
                cd u = Hc(row, i), w = Hc(row, i + 1);
                Hc(row, i) = u * std::conj(cs[static_cast<size_t>(i)]) +
                             w * std::conj(ss[static_cast<size_t>(i)]);
                Hc(row, i + 1) = -u * ss[static_cast<size_t>(i)] +
                                 w * cs[static_cast<size_t>(i)];
            }
            for (int64_t row = 0; row < n; ++row) {
                cd u = Qc(row, i), w = Qc(row, i + 1);
                Qc(row, i) = u * std::conj(cs[static_cast<size_t>(i)]) +
                             w * std::conj(ss[static_cast<size_t>(i)]);
                Qc(row, i + 1) = -u * ss[static_cast<size_t>(i)] +
                                 w * cs[static_cast<size_t>(i)];
            }
        }
        for (int64_t i = 0; i < active; ++i) Hc(i, i) += shift;
    }
    auto values = ndarray<cd>::uninitialized({n});
    for (int64_t i = 0; i < n; ++i) values(i) = Hc(i, i);
    // Eigenvectors by back-substitution on (H - lambda I) y = 0, x = Q y.
    auto vectors = ndarray<cd>::uninitialized({n, n});
    for (int64_t col = 0; col < n; ++col) {
        std::vector<cd> y(static_cast<size_t>(n), cd(0, 0));
        y[static_cast<size_t>(col)] = 1;
        for (int64_t i = col - 1; i >= 0; --i) {
            cd sum = 0;
            for (int64_t j = i + 1; j <= col; ++j)
                sum += Hc(i, j) * y[static_cast<size_t>(j)];
            cd denom = Hc(i, i) - values(col);
            y[static_cast<size_t>(i)] =
                std::abs(denom) < 1e-14 ? cd(0, 0) : -sum / denom;
        }
        double norm = 0;
        for (int64_t i = 0; i < n; ++i) {
            cd acc = 0;
            for (int64_t j = 0; j < n; ++j)
                acc += Qc(i, j) * y[static_cast<size_t>(j)];
            vectors(i, col) = acc;
            norm += std::norm(acc);
        }
        norm = std::sqrt(norm);
        if (norm > 0)
            for (int64_t i = 0; i < n; ++i) vectors(i, col) /= norm;
    }
    // Inverse iteration: refine each vector against (A - (lambda+eps) I)
    // so repeated/clustered eigenvalues still get accurate vectors.
    for (int64_t col = 0; col < n; ++col) {
        for (int iter = 0; iter < 2; ++iter) {
            // Build shifted matrix, LU with partial pivoting (complex).
            auto M = ndarray<cd>::uninitialized({n, n});
            cd shift = values(col) +
                       cd(1e-12, 1e-12) *
                           (1.0 + std::abs(values(col)));
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                    M(i, j) = cd(a0(i, j), 0) - (i == j ? shift : cd(0, 0));
            std::vector<cd> rhs(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) rhs[static_cast<size_t>(i)] = vectors(i, col);
            bool singular = false;
            for (int64_t c = 0; c < n && !singular; ++c) {
                int64_t pivot = c;
                for (int64_t i = c + 1; i < n; ++i)
                    if (std::abs(M(i, c)) > std::abs(M(pivot, c))) pivot = i;
                if (std::abs(M(pivot, c)) < 1e-300) { singular = true; break; }
                if (pivot != c) {
                    for (int64_t j = 0; j < n; ++j) std::swap(M(c, j), M(pivot, j));
                    std::swap(rhs[static_cast<size_t>(c)], rhs[static_cast<size_t>(pivot)]);
                }
                for (int64_t i = c + 1; i < n; ++i) {
                    cd f = M(i, c) / M(c, c);
                    for (int64_t j = c; j < n; ++j) M(i, j) -= f * M(c, j);
                    rhs[static_cast<size_t>(i)] -= f * rhs[static_cast<size_t>(c)];
                }
            }
            if (singular) break;
            std::vector<cd> sol(static_cast<size_t>(n), cd(0, 0));
            for (int64_t i = n - 1; i >= 0; --i) {
                cd acc = rhs[static_cast<size_t>(i)];
                for (int64_t j = i + 1; j < n; ++j) acc -= M(i, j) * sol[static_cast<size_t>(j)];
                sol[static_cast<size_t>(i)] = acc / M(i, i);
            }
            double norm = 0;
            for (cd v : sol) norm += std::norm(v);
            norm = std::sqrt(norm);
            if (!(norm > 0) || !std::isfinite(norm)) break;
            for (int64_t i = 0; i < n; ++i)
                vectors(i, col) = sol[static_cast<size_t>(i)] / norm;
        }
    }
    return {values, vectors};
}

template <typename A>
ndarray<double> pinv(const ndarray<A>& a_in, double rcond = 1e-15) {
    auto sv = svd(a_in);
    double cutoff = rcond * (sv.s.size() ? sv.s(0) : 0);
    auto sinv = zeros<double>(Shape{sv.Vt.shape(0), sv.U.shape(1)});
    for (int64_t i = 0; i < sv.s.size(); ++i)
        if (sv.s(i) > cutoff) sinv(i, i) = 1.0 / sv.s(i);
    return matmul(matmul(sv.Vt.T(), sinv), sv.U.T());
}

template <typename A, typename B>
LstsqResult lstsq(const ndarray<A>& a_in, const ndarray<B>& b_in,
                  double rcond = 1e-15) {
    auto a = a_in.template astype<double>();
    auto b = b_in.template astype<double>();
    bool b_1d = b.ndim() == 1;
    if (b_1d) b = b.reshape({b.size(), 1});
    auto sv = svd(a);
    double cutoff = rcond * (sv.s.size() ? sv.s(0) : 0);
    int64_t rank = 0;
    auto sinv = zeros<double>(Shape{sv.Vt.shape(0), sv.U.shape(1)});
    for (int64_t i = 0; i < sv.s.size(); ++i)
        if (sv.s(i) > cutoff) { sinv(i, i) = 1.0 / sv.s(i); ++rank; }
    auto x = matmul(matmul(matmul(sv.Vt.T(), sinv), sv.U.T()), b);
    auto resid = matmul(a, x) - b;
    double r = 0;
    auto rf = resid.ravel();
    for (int64_t i = 0; i < rf.size(); ++i) r += rf(i) * rf(i);
    LstsqResult out;
    out.x = b_1d ? x.reshape({x.size()}) : x;
    out.residual = r;
    out.rank = rank;
    return out;
}

template <typename A>
int64_t matrix_rank(const ndarray<A>& a_in, double tol = -1) {
    auto sv = svd(a_in);
    if (sv.s.size() == 0 || sv.s(0) == 0) return 0;
    double cutoff = tol >= 0 ? tol
                             : sv.s(0) * std::max(a_in.shape(0),
                                                  a_in.shape(1)) * 2.2e-16;
    int64_t rank = 0;
    for (int64_t i = 0; i < sv.s.size(); ++i)
        if (sv.s(i) > cutoff) ++rank;
    return rank;
}

template <typename A>
double cond(const ndarray<A>& a_in) {
    auto sv = svd(a_in);
    if (sv.s.size() == 0) return 0;
    double smallest = sv.s(sv.s.size() - 1);
    if (smallest == 0) return std::numeric_limits<double>::infinity();
    return sv.s(0) / smallest;
}

template <typename A>
std::pair<double, double> slogdet(const ndarray<A>& a_in) {
    auto a = a_in.template astype<double>().copy();
    int64_t n = a.shape(0);
    double sign = 1, logabs = 0;
    for (int64_t col = 0; col < n; ++col) {
        int64_t pivot = col;
        for (int64_t i = col + 1; i < n; ++i)
            if (std::fabs(a(i, col)) > std::fabs(a(pivot, col))) pivot = i;
        if (a(pivot, col) == 0) return {0.0, -std::numeric_limits<double>::infinity()};
        if (pivot != col) {
            sign = -sign;
            for (int64_t j = 0; j < n; ++j) std::swap(a(col, j), a(pivot, j));
        }
        sign *= (a(col, col) > 0 ? 1 : -1);
        logabs += std::log(std::fabs(a(col, col)));
        for (int64_t i = col + 1; i < n; ++i) {
            double f = a(i, col) / a(col, col);
            for (int64_t j = col; j < n; ++j) a(i, j) -= f * a(col, j);
        }
    }
    return {sign, logabs};
}

}  // namespace linalg

// Multivariate normal via Cholesky (needs linalg, hence here).
inline ndarray<double> multivariate_normal(Generator& gen,
                                           const ndarray<double>& mean,
                                           const ndarray<double>& cov_mat,
                                           int64_t size = 1) {
    int64_t d = mean.size();
    auto L = linalg::cholesky(cov_mat);
    auto z = gen.standard_normal({size, d});
    auto out = matmul(z, L.T());
    return out + broadcast_to(mean.reshape({1, d}), out.shape());
}



// ---- polynomials (NumPy convention: highest degree first) ----
inline ndarray<double> polyval(const ndarray<double>& p, double x) {
    double acc = 0;
    auto pf = p.ravel();
    for (int64_t i = 0; i < pf.size(); ++i) acc = acc * x + pf(i);
    auto out = ndarray<double>::uninitialized(Shape{});
    out.flat(0) = acc;
    return out;
}
inline ndarray<double> polyval(const ndarray<double>& p,
                               const ndarray<double>& x) {
    auto out = zeros<double>(x.shape());
    auto pf = p.ravel();
    for (int64_t i = 0; i < pf.size(); ++i) out = out * x + pf(i);
    return out;
}
inline ndarray<double> polyadd(const ndarray<double>& a,
                               const ndarray<double>& b) {
    int64_t n = std::max(a.size(), b.size());
    auto out = zeros<double>(Shape{n});
    for (int64_t i = 0; i < a.size(); ++i) out(n - a.size() + i) += a.flat(i);
    for (int64_t i = 0; i < b.size(); ++i) out(n - b.size() + i) += b.flat(i);
    return out;
}
inline ndarray<double> polysub(const ndarray<double>& a,
                               const ndarray<double>& b) {
    return polyadd(a, b * -1.0);
}
inline ndarray<double> polymul(const ndarray<double>& a,
                               const ndarray<double>& b) {
    return convolve(a, b);
}
inline std::pair<ndarray<double>, ndarray<double>> polydiv(
    const ndarray<double>& a, const ndarray<double>& b) {
    int64_t na = a.size(), nb = b.size();
    if (na < nb) return {zeros<double>(Shape{1}), a.copy()};
    auto rem = a.copy();
    auto quot = zeros<double>(Shape{na - nb + 1});
    for (int64_t i = 0; i <= na - nb; ++i) {
        double coef = rem(i) / b.flat(0);
        quot(i) = coef;
        for (int64_t j = 0; j < nb; ++j) rem(i + j) -= coef * b.flat(j);
    }
    auto remainder = rem.slice(0, na - nb + 1, na, 1).copy();
    if (remainder.size() == 0) remainder = zeros<double>(Shape{1});
    return {quot, remainder};
}
inline ndarray<double> polyder(const ndarray<double>& p, int64_t m = 1) {
    ndarray<double> cur = p.copy();
    for (int64_t step = 0; step < m; ++step) {
        int64_t n = cur.size();
        if (n <= 1) return zeros<double>(Shape{1});
        auto out = ndarray<double>::uninitialized({n - 1});
        for (int64_t i = 0; i < n - 1; ++i)
            out(i) = cur(i) * static_cast<double>(n - 1 - i);
        cur = out;
    }
    return cur;
}
inline ndarray<double> polyint(const ndarray<double>& p, int64_t m = 1,
                               double k = 0.0) {
    ndarray<double> cur = p.copy();
    for (int64_t step = 0; step < m; ++step) {
        int64_t n = cur.size();
        auto out = zeros<double>(Shape{n + 1});
        for (int64_t i = 0; i < n; ++i)
            out(i) = cur(i) / static_cast<double>(n - i);
        out(n) = (step == m - 1 ? k : 0.0);
        cur = out;
    }
    return cur;
}
inline ndarray<double> vander(const ndarray<double>& x, int64_t n = -1) {
    if (n < 0) n = x.size();
    auto out = ndarray<double>::uninitialized({x.size(), n});
    for (int64_t i = 0; i < x.size(); ++i) {
        double power = 1;
        for (int64_t j = n - 1; j >= 0; --j) {
            out(i, j) = power;
            power *= x.flat(i);
        }
    }
    return out;
}
inline ndarray<double> polyfit(const ndarray<double>& x,
                               const ndarray<double>& y, int64_t deg) {
    auto V = vander(x, deg + 1);
    return linalg::lstsq(V, y).x;
}
inline ndarray<std::complex<double>> roots(const ndarray<double>& p_in) {
    auto p = p_in.ravel();
    int64_t start = 0;
    while (start < p.size() && p(start) == 0) ++start;
    int64_t n = p.size() - start - 1;  // degree
    if (n <= 0) return ndarray<std::complex<double>>(Shape{0});
    auto comp = zeros<double>(Shape{n, n});
    for (int64_t i = 0; i < n; ++i)
        comp(0, i) = -p(start + 1 + i) / p(start);
    for (int64_t i = 1; i < n; ++i) comp(i, i - 1) = 1;
    return linalg::eig(comp).values;
}

// ---- misc numerics ----
template <typename T>
ndarray<double> kron(const ndarray<T>& a, const ndarray<T>& b) {
    auto af = a.template astype<double>();
    auto bf = b.template astype<double>();
    if (af.ndim() != 2 || bf.ndim() != 2)
        detail::fail("kron: 2-d operands");
    auto out = ndarray<double>::uninitialized(
        {af.shape(0) * bf.shape(0), af.shape(1) * bf.shape(1)});
    for (int64_t i = 0; i < af.shape(0); ++i)
        for (int64_t j = 0; j < af.shape(1); ++j)
            for (int64_t u = 0; u < bf.shape(0); ++u)
                for (int64_t v = 0; v < bf.shape(1); ++v)
                    out(i * bf.shape(0) + u, j * bf.shape(1) + v) =
                        af(i, j) * bf(u, v);
    return out;
}

template <typename T>
ndarray<double> tensordot(const ndarray<T>& a, const ndarray<T>& b,
                          int64_t axes = 2) {
    auto af = a.template astype<double>();
    auto bf = b.template astype<double>();
    int64_t a_free = static_cast<int64_t>(af.ndim()) - axes;
    int64_t b_free = static_cast<int64_t>(bf.ndim()) - axes;
    Shape a_shape, b_shape;
    int64_t a_rows = 1, b_cols = 1, inner = 1;
    for (int64_t i = 0; i < a_free; ++i) {
        a_shape.push_back(af.shape(i));
        a_rows *= af.shape(i);
    }
    for (int64_t i = 0; i < axes; ++i) inner *= af.shape(a_free + i);
    for (int64_t i = 0; i < axes; ++i)
        if (bf.shape(i) != af.shape(a_free + i))
            detail::fail("tensordot: contracted dimensions differ");
    for (int64_t i = 0; i < b_free; ++i) {
        b_shape.push_back(bf.shape(axes + i));
        b_cols *= bf.shape(axes + i);
    }
    auto prod = matmul(af.reshape({a_rows, inner}),
                       bf.reshape({inner, b_cols}));
    Shape out_shape = a_shape;
    out_shape.insert(out_shape.end(), b_shape.begin(), b_shape.end());
    return prod.reshape(out_shape);
}

template <typename T>
ndarray<T> tril(const ndarray<T>& a, int64_t k = 0) {
    auto out = a.copy();
    for (int64_t i = 0; i < out.shape(0); ++i)
        for (int64_t j = 0; j < out.shape(1); ++j)
            if (j > i + k) out(i, j) = T{};
    return out;
}
template <typename T>
ndarray<T> triu(const ndarray<T>& a, int64_t k = 0) {
    auto out = a.copy();
    for (int64_t i = 0; i < out.shape(0); ++i)
        for (int64_t j = 0; j < out.shape(1); ++j)
            if (j < i + k) out(i, j) = T{};
    return out;
}

inline ndarray<int64_t> searchsorted(const ndarray<double>& sorted,
                                     const ndarray<double>& values,
                                     bool side_right = false) {
    auto out = ndarray<int64_t>::uninitialized(values.shape());
    auto vf = values.ravel();
    auto of = out.ravel();
    for (int64_t i = 0; i < vf.size(); ++i) {
        int64_t lo = 0, hi = sorted.size();
        while (lo < hi) {
            int64_t mid = (lo + hi) / 2;
            if (sorted(mid) < vf(i) ||
                (side_right && sorted(mid) == vf(i)))
                lo = mid + 1;
            else
                hi = mid;
        }
        of(i) = lo;
    }
    return out;
}

inline ndarray<int64_t> digitize(const ndarray<double>& x,
                                 const ndarray<double>& bins) {
    auto idx = searchsorted(bins, x, true);
    return idx;
}

template <typename T>
double nansum(const ndarray<T>& a) {
    double s = 0;
    auto f = a.ravel();
    for (int64_t i = 0; i < f.size(); ++i) {
        double v = static_cast<double>(f(i));
        if (!std::isnan(v)) s += v;
    }
    return s;
}
template <typename T>
double nanmean(const ndarray<T>& a) {
    double s = 0;
    int64_t cnt = 0;
    auto f = a.ravel();
    for (int64_t i = 0; i < f.size(); ++i) {
        double v = static_cast<double>(f(i));
        if (!std::isnan(v)) { s += v; ++cnt; }
    }
    return cnt ? s / cnt : std::numeric_limits<double>::quiet_NaN();
}
template <typename T>
double nanmin(const ndarray<T>& a) {
    double best = std::numeric_limits<double>::infinity();
    auto f = a.ravel();
    for (int64_t i = 0; i < f.size(); ++i) {
        double v = static_cast<double>(f(i));
        if (!std::isnan(v)) best = std::min(best, v);
    }
    return best;
}
template <typename T>
double nanmax(const ndarray<T>& a) {
    double best = -std::numeric_limits<double>::infinity();
    auto f = a.ravel();
    for (int64_t i = 0; i < f.size(); ++i) {
        double v = static_cast<double>(f(i));
        if (!std::isnan(v)) best = std::max(best, v);
    }
    return best;
}

// Generic einsum for explicit-output subscripts, e.g. "ij,jk->ik",
// "i,i->", "ij->ji". Correct for any pattern; matmul-shaped patterns
// are faster through matmul(), this is the universal fallback.
inline ndarray<double> einsum(const std::string& subscripts,
                              const std::vector<ndarray<double>>& operands) {
    auto arrow = subscripts.find("->");
    if (arrow == std::string::npos)
        detail::fail("einsum: explicit output '->' required");
    std::string lhs = subscripts.substr(0, arrow);
    std::string rhs = subscripts.substr(arrow + 2);
    std::vector<std::string> labels;
    size_t pos = 0;
    while (true) {
        auto comma = lhs.find(',', pos);
        labels.push_back(lhs.substr(
            pos, comma == std::string::npos ? std::string::npos
                                            : comma - pos));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (labels.size() != operands.size())
        detail::fail("einsum: operand count mismatch");
    // Fast paths for the patterns that dominate real use.
    if (operands.size() == 2 && labels[0] == "ij" && labels[1] == "jk" &&
        rhs == "ik")
        return matmul(operands[0], operands[1]);
    if (operands.size() == 2 && labels[0] == "i" && labels[1] == "i" &&
        rhs.empty()) {
        auto out = ndarray<double>::uninitialized(Shape{});
        out.flat(0) = (operands[0] * operands[1]).sum();
        return out;
    }
    if (operands.size() == 1 && labels[0] == "ij" && rhs == "ji")
        return operands[0].T().copy();
    if (operands.size() == 1 && labels[0] == "ii" && rhs.empty()) {
        auto out = ndarray<double>::uninitialized(Shape{});
        out.flat(0) = trace(operands[0]);
        return out;
    }
    if (operands.size() == 2 && labels[0] == "ij" && labels[1] == "j" &&
        rhs == "i")
        return matmul(operands[0], operands[1]);
    if (operands.size() == 2 && labels[0] == "i" && labels[1] == "j" &&
        rhs == "ij")
        return outer(operands[0], operands[1]);
    std::map<char, int64_t> dims;
    for (size_t o = 0; o < operands.size(); ++o) {
        if (labels[o].size() != operands[o].ndim())
            detail::fail("einsum: label count != ndim");
        for (size_t d = 0; d < labels[o].size(); ++d) {
            char c = labels[o][d];
            int64_t dim = operands[o].shape(static_cast<int64_t>(d));
            auto it = dims.find(c);
            if (it == dims.end()) dims[c] = dim;
            else if (it->second != dim)
                detail::fail("einsum: dimension mismatch for label");
        }
    }
    std::vector<char> all_labels;
    for (auto& kv : dims) all_labels.push_back(kv.first);
    Shape out_shape;
    for (char c : rhs) out_shape.push_back(dims[c]);
    auto out = zeros<double>(out_shape);
    std::map<char, int64_t> index;
    std::function<void(size_t)> recurse = [&](size_t li) {
        if (li == all_labels.size()) {
            double prod = 1;
            for (size_t o = 0; o < operands.size(); ++o) {
                std::vector<int64_t> idx;
                for (char c : labels[o]) idx.push_back(index[c]);
                prod *= operands[o](idx);
            }
            if (rhs.empty()) {
                out.flat(0) += prod;
            } else {
                std::vector<int64_t> idx;
                for (char c : rhs) idx.push_back(index[c]);
                out(idx) += prod;
            }
            return;
        }
        char c = all_labels[li];
        for (int64_t i = 0; i < dims[c]; ++i) {
            index[c] = i;
            recurse(li + 1);
        }
    };
    recurse(0);
    return out;
}

namespace fft {
// Hermitian FFT pair (input spectrum of a real signal).
inline ndarray<double> ihfft(const ndarray<std::complex<double>>& a,
                             int64_t n = -1) {
    int64_t m = a.shape(a.ndim() - 1);
    if (n < 0) n = 2 * (m - 1);
    return irfft(conj(a), n);
}
inline ndarray<std::complex<double>> hfft(const ndarray<double>& a,
                                          int64_t n = -1) {
    int64_t m = a.shape(a.ndim() - 1);
    if (n < 0) n = 2 * (m - 1);
    return conj(rfft(a, n));
}
}  // namespace fft


}  // namespace hknd
