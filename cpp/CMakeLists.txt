cmake_minimum_required(VERSION 3.18)
project(flowmaker CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
add_compile_options(-Wall -Wextra)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# C++ unit tests (doctest, vendored single header)
add_executable(flowmaker_tests tests/test_core.cpp)
target_include_directories(flowmaker_tests PRIVATE third_party)
enable_testing()
add_test(NAME flowmaker_tests COMMAND flowmaker_tests)

# Python module
execute_process(COMMAND python3 -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_flowmaker src/bindings.cpp)
set_target_properties(_flowmaker PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../python)
