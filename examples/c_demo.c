/* HKND from plain C — the same core, linked. */
#include <hknd/hknd_c.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    printf("HKND %s via C ABI, threads=%d, blas=%s\n", hknd_version(),
           hknd_get_num_threads(), hknd_blas_available() ? "yes" : "built-in");

    int64_t shape[2] = {2, 3};
    double vals[6] = {1, 2, 3, 4, 5, 6};
    hknd_array* a = hknd_from_data(2, shape, HKND_F64, vals);
    hknd_array* b = hknd_add(a, a);
    printf("sum(a+a) = %.1f (expect 42)\n", hknd_sum(b));

    int64_t shape_t[2] = {3, 2};
    double vals_t[6] = {1, 0, 0, 1, 1, 1};
    hknd_array* t = hknd_from_data(2, shape_t, HKND_F64, vals_t);
    hknd_array* c = hknd_matmul(a, t);
    const double* cd = (const double*)hknd_const_data(c);
    printf("a @ t = [[%.0f %.0f] [%.0f %.0f]] (expect [[4 5] [10 11]])\n",
           cd[0], cd[1], cd[2], cd[3]);

    int64_t n = 256;
    hknd_array* sig = hknd_create(1, &n, HKND_F64);
    double* sd = (double*)hknd_data(sig);
    for (int64_t i = 0; i < n; ++i)
        sd[i] = sin(2 * 3.141592653589793 * 8 * i / n);
    hknd_array* mag = hknd_rfft_magnitude(sig);
    const double* md = (const double*)hknd_const_data(mag);
    int64_t peak = 0;
    for (int64_t i = 1; i < hknd_size(mag); ++i)
        if (md[i] > md[peak]) peak = i;
    printf("rfft peak bin = %lld (expect 8)\n", (long long)peak);

    int ok = hknd_sum(b) == 42 && cd[0] == 4 && cd[3] == 11 && peak == 8;
    hknd_free(a); hknd_free(b); hknd_free(t); hknd_free(c);
    hknd_free(sig); hknd_free(mag);
    printf(ok ? "C ABI OK\n" : "C ABI FAILED\n");
    return ok ? 0 : 1;
}
