cmake_minimum_required(VERSION 3.24)
project(tsy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(tsy src/bond.cpp src/curve.cpp)
target_include_directories(tsy PUBLIC include)
target_compile_options(tsy PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(tsy PROPERTIES POSITION_INDEPENDENT_CODE ON)

option(TSY_BUILD_TESTS "Build C++ tests" ON)
if(TSY_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.8.1)
  FetchContent_MakeAvailable(Catch2)

  enable_testing()
  add_executable(tsy_tests tests/test_tsy.cpp)
  target_link_libraries(tsy_tests PRIVATE tsy Catch2::Catch2WithMain)
  add_test(NAME tsy_tests COMMAND tsy_tests)
endif()

# Python extension, built only when installed through scikit-build-core (pip install .)
if(SKBUILD)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_tsy src/bindings.cpp)
  target_link_libraries(_tsy PRIVATE tsy)
  install(TARGETS _tsy DESTINATION tsy)
endif()
