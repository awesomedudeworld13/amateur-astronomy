cmake_minimum_required(VERSION 3.20)
project(stellar_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  add_compile_options(/W4 /utf-8 /Zc:__cplusplus)
endif()

add_library(engine STATIC src/stellar_engine.cpp)
target_include_directories(engine PUBLIC include)

enable_testing()
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE engine)
add_test(NAME engine COMMAND test_engine ${CMAKE_CURRENT_SOURCE_DIR}/../data/mist)

# Python module. pybind11 comes from pip; configure with
#   -Dpybind11_DIR=<python -m pybind11 --cmakedir> -DPython_EXECUTABLE=<venv python>
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG)
if(pybind11_FOUND)
  pybind11_add_module(stellar_engine bindings.cpp)
  target_link_libraries(stellar_engine PRIVATE engine)
  # Only the optimized Release .pyd goes next to astroml/*.py (a Debug one loads tracks ~10x slower);
  # Debug builds of the module stay in cpp/build/Debug.
  set_target_properties(stellar_engine PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/../python/astroml")
endif()
