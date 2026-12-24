cmake_minimum_required(VERSION 3.16)
project(hknd VERSION 0.2.0 LANGUAGES CXX)

add_library(hknd INTERFACE)
target_include_directories(hknd INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(hknd INTERFACE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(hknd INTERFACE Threads::Threads)

# BLAS is auto-detected at runtime (dlopen) as an accelerator; the
# built-in kernel always functions without it. Nothing is optional,
# so there is no BLAS build option — only the dl library to link.
target_link_libraries(hknd INTERFACE ${CMAKE_DL_LIBS})

add_library(hknd_c SHARED src/hknd_c.cpp)
target_link_libraries(hknd_c PUBLIC hknd)

option(HKND_BUILD_TESTS "Build HKND tests/demo/bench" ON)
if(HKND_BUILD_TESTS)
    add_executable(test_hknd tests/test_hknd.cpp)
    target_link_libraries(test_hknd PRIVATE hknd)
    add_executable(hknd_demo examples/demo.cpp)
    target_link_libraries(hknd_demo PRIVATE hknd)
    add_executable(hknd_bench bench/bench.cpp)
    target_link_libraries(hknd_bench PRIVATE hknd)
    enable_testing()
    add_test(NAME hknd_tests COMMAND test_hknd)
endif()
