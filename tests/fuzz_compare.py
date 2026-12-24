"""Compare HKND fuzz cases against NumPy. Usage: fuzz_compare.py <dir>"""
import os
import sys

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "fuzz_cases"
passed = failed = 0
failures = []

def load(cid, name):
    return np.load(os.path.join(d, f"case{cid}_{name}.npy"))

for line in open(os.path.join(d, "manifest.txt")):
    parts = line.split()
    cid, op, params = int(parts[0]), parts[1], parts[2:]
    out = load(cid, "out")
    try:
        a = load(cid, "in0")
        b = load(cid, "in1") if os.path.exists(
            os.path.join(d, f"case{cid}_in1.npy")) else None
        if op == "add": exp = a + b
        elif op == "mul": exp = a * b
        elif op == "sub": exp = a - b
        elif op == "sum_axis": exp = a.sum(axis=int(params[0]))
        elif op == "mean_axis": exp = a.mean(axis=int(params[0]))
        elif op == "transpose_add": exp = a + b.T
        elif op == "slice_rows": exp = a[int(params[0])::int(params[1])]
        elif op == "matmul": exp = a @ b
        elif op == "fft": exp = np.fft.fft(a)
        elif op == "rfft": exp = np.fft.rfft(a)
        elif op == "take0": exp = np.take(a, b, axis=0)
        elif op == "mask_gt0": exp = a[a > 0]
        elif op == "sort_axis": exp = np.sort(a, axis=int(params[0]))
        elif op == "argsort_axis":
            # ties may order differently; compare sorted values instead
            exp = np.take_along_axis(
                a, out.astype(int), axis=int(params[0]))
            got = np.sort(a, axis=int(params[0]))
            assert exp.shape == got.shape and np.allclose(exp, got), \
                "argsort does not sort"
            passed += 1
            continue
        elif op == "qr_q":
            r = load(cid, "aux")
            assert np.allclose(out @ r, a, atol=1e-9), "QR recon"
            k = out.shape[1]
            assert np.allclose(out.T @ out, np.eye(k), atol=1e-9), "QR orth"
            passed += 1
            continue
        elif op == "svd_s": exp = np.linalg.svd(a, compute_uv=False)
        elif op == "eigh_values": exp = np.linalg.eigvalsh(a)
        elif op == "solve": exp = np.linalg.solve(a, b)
        elif op == "convolve": exp = np.convolve(a, b)
        elif op == "pad":
            modes = ["constant", "edge", "reflect", "wrap"]
            p0, p1, mode = int(params[0]), int(params[1]), int(params[2])
            exp = np.pad(a, ((p0, p0), (p1, p1)), mode=modes[mode])
        elif op == "tile": exp = np.tile(a, (int(params[0]), int(params[0])))
        elif op == "repeat1": exp = np.repeat(a, int(params[0]), axis=1)
        elif op == "percentile":
            exp = np.array([np.percentile(a, float(params[0]))])
        elif op == "cumsum": exp = np.cumsum(a, axis=int(params[0]))
        elif op == "diff": exp = np.diff(a, axis=int(params[0]))
        elif op == "exp": exp = np.exp(a)
        elif op == "sin": exp = np.sin(a)
        elif op == "sqrt_abs": exp = np.sqrt(np.abs(a))
        elif op == "eig_values":
            exp = np.linalg.eigvals(a)
            key = lambda v: sorted(v, key=lambda z: (round(z.real, 6),
                                                     round(z.imag, 6)))
            assert np.allclose(key(out), key(exp), atol=1e-6), \
                f"eig {key(out)} vs {key(exp)}"
            passed += 1
            continue
        else:
            raise ValueError(f"unknown op {op}")
        assert out.shape == exp.shape, f"shape {out.shape} vs {exp.shape}"
        assert np.allclose(out, exp, rtol=1e-9, atol=1e-9), \
            f"max err {np.max(np.abs(out - exp))}"
        passed += 1
    except Exception as e:
        failed += 1
        failures.append(f"case {cid} {op}: {e}")

print(f"fuzz vs NumPy: {passed} passed, {failed} failed")
for f in failures[:20]:
    print("FAIL", f)
sys.exit(1 if failed else 0)
