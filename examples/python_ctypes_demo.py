"""HKND from Python via ctypes — no NumPy required to link the core.

Usage: python3 examples/python_ctypes_demo.py [path/to/libhknd.so]
"""
import ctypes
import math
import os
import sys

lib_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "build", "libhknd.so")
lib = ctypes.CDLL(os.path.abspath(lib_path))

lib.hknd_version.restype = ctypes.c_char_p
lib.hknd_create.restype = ctypes.c_void_p
lib.hknd_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
                            ctypes.c_int]
lib.hknd_from_data.restype = ctypes.c_void_p
lib.hknd_data.restype = ctypes.c_void_p
lib.hknd_sum.restype = ctypes.c_double
lib.hknd_add.restype = ctypes.c_void_p
lib.hknd_rfft_magnitude.restype = ctypes.c_void_p
lib.hknd_size.restype = ctypes.c_int64

print("HKND", lib.hknd_version().decode(), "via ctypes, blas =",
      bool(lib.hknd_blas_available()))

shape = (ctypes.c_int64 * 2)(2, 3)
vals = (ctypes.c_double * 6)(1, 2, 3, 4, 5, 6)
a = lib.hknd_from_data(2, shape, 0, vals)
b = lib.hknd_add(a, a)
print("sum(a+a) =", lib.hknd_sum(b), "(expect 42)")

n = 256
sig = lib.hknd_create(1, (ctypes.c_int64 * 1)(n), 0)
data = (ctypes.c_double * n).from_address(lib.hknd_data(sig))
for i in range(n):
    data[i] = math.sin(2 * math.pi * 8 * i / n)
mag = lib.hknd_rfft_magnitude(sig)
mdata = (ctypes.c_double * lib.hknd_size(mag)).from_address(
    lib.hknd_data(mag))
peak = max(range(len(mdata)), key=lambda i: mdata[i])
print("rfft peak bin =", peak, "(expect 8)")

assert lib.hknd_sum(b) == 42 and peak == 8
for p in (a, b, sig, mag):
    lib.hknd_free(p)
print("ctypes link OK")
