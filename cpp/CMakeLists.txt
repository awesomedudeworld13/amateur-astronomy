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

if(NOT SKBUILD)  # the physics tests need the repo's data/mist, so only in a repo build
  enable_testing()
  add_executable(test_engine tests/test_engine.cpp)
  target_link_libraries(test_engine PRIVATE engine)
  add_test(NAME engine COMMAND test_engine ${CMAKE_CURRENT_SOURCE_DIR}/../data/mist)
endif()

# Python module. Uses the repo's .venv Python, and asks it where pip installed pybind11,
# so no paths need passing in from VS Code or the command line.
set(VENV_PY "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/Scripts/python.exe")
if(NOT Python_EXECUTABLE AND EXISTS "${VENV_PY}")
  set(Python_EXECUTABLE "${VENV_PY}")
endif()
if(NOT pybind11_DIR AND Python_EXECUTABLE)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
set(PYBIND11_FINDPYTHON ON)
# REQUIRED: if pybind11 is missing, fail loudly instead of silently building without the module.
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(stellar_engine bindings.cpp)
target_link_libraries(stellar_engine PRIVATE engine)
if(SKBUILD)
  # pip install (scikit-build-core sets SKBUILD): put the module inside the installed package.
  install(TARGETS stellar_engine DESTINATION ${SKBUILD_PROJECT_NAME})
else()
  # Repo build: only the optimized Release .pyd goes next to amateurastro/*.py (a Debug one loads
  # tracks ~10x slower); Debug builds of the module stay in cpp/build/Debug.
  set_target_properties(stellar_engine PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/../python/amateurastro")
endif()
