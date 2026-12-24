// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hyper Kasual Ent.
// HKND C ABI implementation. Compile into a shared library:
//   g++ -std=c++17 -O3 -fPIC -shared -Iinclude src/hknd_c.cpp -o libhknd.so -pthread
#include <hknd/hknd.hpp>
#include <hknd/hknd_c.h>

#include <cstring>
#include <memory>
#include <variant>

using namespace hknd;

struct hknd_array {
    int dtype;
    std::variant<ndarray<double>, ndarray<float>, ndarray<int64_t>,
                 ndarray<int32_t>>
        v;
};

namespace {

Shape to_shape(int ndim, const int64_t* shape) {
    return Shape(shape, shape + ndim);
}

template <typename F>
hknd_array* dispatch2(const hknd_array* a, const hknd_array* b, F&& f) {
    // Promote both to the wider dtype, then apply f.
    int dtype = std::min(a->dtype, b->dtype);  // f64 < f32 < i64 < i32
    auto make = [&](auto arr) -> hknd_array* {
        auto* out = new hknd_array();
        out->dtype = dtype;
        out->v = std::move(arr);
        return out;
    };
    try {
        switch (dtype) {
            case HKND_F64: {
                auto av = std::visit(
                    [](const auto& x) { return x.template astype<double>(); },
                    a->v);
                auto bv = std::visit(
                    [](const auto& x) { return x.template astype<double>(); },
                    b->v);
                return make(f(av, bv));
            }
            case HKND_F32: {
                auto av = std::visit(
                    [](const auto& x) { return x.template astype<float>(); },
                    a->v);
                auto bv = std::visit(
                    [](const auto& x) { return x.template astype<float>(); },
                    b->v);
                return make(f(av, bv));
            }
            case HKND_I64: {
                auto av = std::visit(
                    [](const auto& x) { return x.template astype<int64_t>(); },
                    a->v);
                auto bv = std::visit(
                    [](const auto& x) { return x.template astype<int64_t>(); },
                    b->v);
                return make(f(av, bv));
            }
            default: {
                auto av = std::visit(
                    [](const auto& x) { return x.template astype<int32_t>(); },
                    a->v);
                auto bv = std::visit(
                    [](const auto& x) { return x.template astype<int32_t>(); },
                    b->v);
                return make(f(av, bv));
            }
        }
    } catch (...) {
        return nullptr;
    }
}

}  // namespace

extern "C" {

const char* hknd_version(void) { return hknd::version(); }
void hknd_set_num_threads(int n) { hknd::set_num_threads(n); }
int hknd_get_num_threads(void) { return hknd::get_num_threads(); }
int hknd_blas_available(void) { return hknd::blas_available() ? 1 : 0; }

hknd_array* hknd_create(int ndim, const int64_t* shape, int dtype) {
    try {
        auto* out = new hknd_array();
        out->dtype = dtype;
        Shape s = to_shape(ndim, shape);
        switch (dtype) {
            case HKND_F64: out->v = ndarray<double>(s); break;
            case HKND_F32: out->v = ndarray<float>(s); break;
            case HKND_I64: out->v = ndarray<int64_t>(s); break;
            case HKND_I32: out->v = ndarray<int32_t>(s); break;
            default: delete out; return nullptr;
        }
        return out;
    } catch (...) {
        return nullptr;
    }
}

hknd_array* hknd_from_data(int ndim, const int64_t* shape, int dtype,
                           const void* data) {
    hknd_array* out = hknd_create(ndim, shape, dtype);
    if (!out) return nullptr;
    size_t elem = dtype == HKND_F64 || dtype == HKND_I64 ? 8 : 4;
    std::memcpy(hknd_data(out), data,
                static_cast<size_t>(hknd_size(out)) * elem);
    return out;
}

void hknd_free(hknd_array* a) { delete a; }

int hknd_ndim(const hknd_array* a) {
    return std::visit([](const auto& x) { return (int)x.ndim(); }, a->v);
}
int64_t hknd_shape(const hknd_array* a, int axis) {
    return std::visit([&](const auto& x) { return x.shape(axis); }, a->v);
}
int64_t hknd_size(const hknd_array* a) {
    return std::visit([](const auto& x) { return x.size(); }, a->v);
}
int hknd_dtype_of(const hknd_array* a) { return a->dtype; }
void* hknd_data(hknd_array* a) {
    return std::visit(
        [](auto& x) -> void* {
            auto c = x.is_contiguous() ? x : x.copy();
            x = c;
            return x.data();
        },
        a->v);
}
const void* hknd_const_data(const hknd_array* a) {
    return hknd_data(const_cast<hknd_array*>(a));
}
void hknd_fill(hknd_array* a, double value) {
    std::visit(
        [&](auto& x) {
            using T = typename std::decay_t<decltype(x)>::value_type;
            x.fill(static_cast<T>(value));
        },
        a->v);
}

hknd_array* hknd_add(const hknd_array* a, const hknd_array* b) {
    return dispatch2(a, b, [](const auto& x, const auto& y) { return x + y; });
}
hknd_array* hknd_sub(const hknd_array* a, const hknd_array* b) {
    return dispatch2(a, b, [](const auto& x, const auto& y) { return x - y; });
}
hknd_array* hknd_mul(const hknd_array* a, const hknd_array* b) {
    return dispatch2(a, b, [](const auto& x, const auto& y) { return x * y; });
}
hknd_array* hknd_div(const hknd_array* a, const hknd_array* b) {
    return dispatch2(a, b, [](const auto& x, const auto& y) { return x / y; });
}
hknd_array* hknd_matmul(const hknd_array* a, const hknd_array* b) {
    return dispatch2(a, b,
                     [](const auto& x, const auto& y) { return matmul(x, y); });
}
double hknd_sum(const hknd_array* a) {
    return std::visit(
        [](const auto& x) { return static_cast<double>(x.sum()); }, a->v);
}
double hknd_mean(const hknd_array* a) {
    return std::visit([](const auto& x) { return x.mean(); }, a->v);
}
hknd_array* hknd_rfft_magnitude(const hknd_array* a) {
    try {
        auto sig = std::visit(
            [](const auto& x) { return x.template astype<double>(); }, a->v);
        if (sig.ndim() != 1) return nullptr;
        auto mag = abs(fft::rfft(sig));
        auto* out = new hknd_array();
        out->dtype = HKND_F64;
        out->v = mag;
        return out;
    } catch (...) {
        return nullptr;
    }
}

}  // extern "C"
