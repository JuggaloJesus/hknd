// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hyper Kasual Ent.
/* HKND C ABI — link the same computational core from C, Python (ctypes),
 * Rust, Go, or anything that speaks C. Build src/hknd_c.cpp into
 * libhknd.so / hknd.dll and link against it.
 *
 * NOTHING IS OPTIONAL: every function here works with no BLAS, no
 * Python, and no other library present. A system BLAS, if found at
 * runtime, only accelerates matmul.
 */
#ifndef HKND_C_H
#define HKND_C_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hknd_array hknd_array;

enum hknd_dtype {
    HKND_F64 = 0,
    HKND_F32 = 1,
    HKND_I64 = 2,
    HKND_I32 = 3
};

const char* hknd_version(void);
void hknd_set_num_threads(int n);
int hknd_get_num_threads(void);
int hknd_blas_available(void); /* 1 if a system BLAS was auto-detected */

/* Zero-initialized array. shape has ndim entries. NULL on failure. */
hknd_array* hknd_create(int ndim, const int64_t* shape, int dtype);
/* Wrap existing contiguous data (copied). */
hknd_array* hknd_from_data(int ndim, const int64_t* shape, int dtype,
                           const void* data);
void hknd_free(hknd_array* a);

int hknd_ndim(const hknd_array* a);
int64_t hknd_shape(const hknd_array* a, int axis);
int64_t hknd_size(const hknd_array* a);
int hknd_dtype_of(const hknd_array* a);
/* Pointer to contiguous element storage (row-major). The array is
 * always contiguous through this API. */
void* hknd_data(hknd_array* a);
const void* hknd_const_data(const hknd_array* a);

void hknd_fill(hknd_array* a, double value);

/* Elementwise with broadcasting. Result dtype follows the inputs
 * (f64 wins over f32 wins over integers). NULL on shape error. */
hknd_array* hknd_add(const hknd_array* a, const hknd_array* b);
hknd_array* hknd_sub(const hknd_array* a, const hknd_array* b);
hknd_array* hknd_mul(const hknd_array* a, const hknd_array* b);
hknd_array* hknd_div(const hknd_array* a, const hknd_array* b);

/* Matrix multiply (1-d/2-d). Built-in kernel always; BLAS accelerates
 * large float/double cases when present. */
hknd_array* hknd_matmul(const hknd_array* a, const hknd_array* b);

double hknd_sum(const hknd_array* a);
double hknd_mean(const hknd_array* a);

/* Real FFT magnitude spectrum: input 1-d real, output f64 length n/2+1.
 * Any length works (radix-2 / Bluestein). */
hknd_array* hknd_rfft_magnitude(const hknd_array* a);

#ifdef __cplusplus
}
#endif

#endif /* HKND_C_H */
