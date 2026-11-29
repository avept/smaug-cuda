cmake_minimum_required(VERSION 3.25)

project(smaug VERSION 0.9.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SMAUG_ENABLE_CUDA "Build CUDA arithmetic backends" OFF)
option(SMAUG_BUILD_TESTS "Build Google Test suites" ON)
option(SMAUG_BUILD_BENCHMARKS "Build benchmark runner" OFF)
option(SMAUG_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(SMAUG_ENABLE_PROFILING "Keep frame pointers for Linux perf" OFF)

if(SMAUG_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
endif()

find_package(OpenSSL 3 REQUIRED)
set(SMAUG_OPENSSL_INCLUDES "${OPENSSL_INCLUDE_DIR}")
if(EXISTS "${OPENSSL_INCLUDE_DIR}/x86_64-linux-gnu/openssl/opensslconf.h")
  get_filename_component(_smaug_openssl_arch "${OPENSSL_INCLUDE_DIR}/x86_64-linux-gnu" ABSOLUTE)
  list(APPEND SMAUG_OPENSSL_INCLUDES "${_smaug_openssl_arch}")
endif()
if(NOT TARGET OpenSSL::Crypto)
  add_library(OpenSSL::Crypto UNKNOWN IMPORTED)
  set_target_properties(OpenSSL::Crypto PROPERTIES
    IMPORTED_LOCATION "${OPENSSL_CRYPTO_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SMAUG_OPENSSL_INCLUDES}"
  )
endif()
if(NOT TARGET OpenSSL::SSL)
  add_library(OpenSSL::SSL UNKNOWN IMPORTED)
  set_target_properties(OpenSSL::SSL PROPERTIES
    IMPORTED_LOCATION "${OPENSSL_SSL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SMAUG_OPENSSL_INCLUDES}"
  )
endif()

add_library(smaug STATIC
  src/secure.cpp
  src/codec.cpp
  src/random.cpp
  src/crypto/hash.cpp
  src/crypto/drbg.cpp
  src/protocol/sampling.cpp
  src/backend/arith.cpp
  src/backend/workspace.cpp
  src/protocol/pke.cpp
  src/kem.cpp
)
target_include_directories(smaug
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${SMAUG_OPENSSL_INCLUDES}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(smaug PUBLIC OpenSSL::Crypto OpenSSL::SSL)
target_compile_features(smaug PUBLIC cxx_std_20)

if(SMAUG_ENABLE_CUDA)
  target_sources(smaug PRIVATE src/backend/cuda/arith.cu)
  target_compile_definitions(smaug PUBLIC SMAUG_ENABLE_CUDA=1)
  set_target_properties(smaug PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(smaug PUBLIC CUDA::cudart)
  if(CUDAToolkit_LIBRARY_DIR)
    set_target_properties(smaug PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  endif()
endif()

target_compile_options(smaug PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wnon-virtual-dtor>
)

if(SMAUG_ENABLE_SANITIZERS)
  if(SMAUG_ENABLE_CUDA)
    message(FATAL_ERROR "AddressSanitizer and UndefinedBehaviorSanitizer are supported on CPU builds only.")
  endif()
  target_compile_options(smaug PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(smaug PUBLIC -fsanitize=address,undefined)
endif()

if(SMAUG_ENABLE_PROFILING)
  target_compile_options(smaug PUBLIC -fno-omit-frame-pointer -g)
endif()

add_executable(smaug_cli apps/smaug_cli.cpp)
target_link_libraries(smaug_cli PRIVATE smaug)

if(SMAUG_BUILD_TESTS)
  include(CTest)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(smaug_tests
    tests/unit/math_test.cpp
    tests/unit/crypto_test.cpp
    tests/unit/packing_test.cpp
    tests/integration/kem_test.cpp
    tests/kat/kat_test.cpp
    tests/kat/parser_test.cpp
    tests/negative/negative_test.cpp
    tests/batch/batch_test.cpp
    tests/differential/backend_test.cpp
    tests/interoperability/cross_test.cpp
    tests/cli/cli_test.cpp
  )
  target_link_libraries(smaug_tests PRIVATE smaug GTest::gtest_main)
  target_include_directories(smaug_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(smaug_tests PRIVATE SMAUG_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                                               "SMAUG_CLI_PATH=\"$<TARGET_FILE:smaug_cli>\"")
  target_compile_options(smaug_tests PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
  include(GoogleTest)
  gtest_discover_tests(smaug_tests PROPERTIES LABELS "unit")
endif()

if(SMAUG_BUILD_BENCHMARKS)
  include(FetchContent)
  FetchContent_Declare(
    googlebenchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googlebenchmark)
  configure_file(src/build_info.hpp.in ${CMAKE_CURRENT_BINARY_DIR}/generated/build_info.hpp @ONLY)
  add_executable(smaug_bench benchmarks/bench_main.cpp)
  target_link_libraries(smaug_bench PRIVATE smaug benchmark::benchmark)
  target_include_directories(smaug_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                 ${CMAKE_CURRENT_BINARY_DIR}/generated)
  target_compile_definitions(smaug_bench PRIVATE SMAUG_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
endif()

message(STATUS "SMAUG CUDA support: ${SMAUG_ENABLE_CUDA}")
message(STATUS "OpenSSL ${OPENSSL_VERSION}")
