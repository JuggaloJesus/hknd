#!/usr/bin/env bash
# Build + run HKND tests, demo, fuzz, benchmarks. Usage: ./build.sh [bench|fuzz]
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-g++}"
mkdir -p build
echo "== tests =="
"$CXX" -std=c++17 -O2 -Wall -Wextra -Iinclude -pthread tests/test_hknd.cpp -o build/test_hknd
(cd build && ./test_hknd)
echo "== C ABI (libhknd + C demo + Python ctypes) =="
"$CXX" -std=c++17 -O3 -fPIC -shared -Iinclude -pthread src/hknd_c.cpp -o build/libhknd.so
cc -O2 -Iinclude examples/c_demo.c -Lbuild -lhknd -Wl,-rpath,'$ORIGIN' -o build/c_demo -lm
./build/c_demo
if command -v python3 >/dev/null; then
  python3 examples/python_ctypes_demo.py build/libhknd.so
fi
echo "== demo =="
"$CXX" -std=c++17 -O2 -Wall -Wextra -Iinclude -pthread examples/demo.cpp -o build/demo
(cd build && ./demo)
if [[ "${1:-}" == "fuzz" ]]; then
  echo "== differential fuzz vs NumPy =="
  "$CXX" -std=c++17 -O2 -pthread -Iinclude tests/fuzz_hknd.cpp -o build/fuzz_hknd
  rm -rf build/fuzz_cases
  ./build/fuzz_hknd build/fuzz_cases "${2:-1500}" "${3:-12345}"
  python3 tests/fuzz_compare.py build/fuzz_cases
fi
if [[ "${1:-}" == "bench" ]]; then
  echo "== bench (hknd) =="
  "$CXX" -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude -pthread bench/bench.cpp -o build/bench
  ./build/bench
  if python3 -c "import numpy" 2>/dev/null; then
    echo "== bench (numpy, same workloads) =="
    python3 bench/bench_numpy.py
  fi
fi
