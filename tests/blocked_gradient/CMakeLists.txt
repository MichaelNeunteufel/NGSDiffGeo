cmake_minimum_required(VERSION 3.19)
project(blocked_gradient_regression LANGUAGES CXX)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(Catch2 3 REQUIRED)
foreach(package IN ITEMS Netgen NGSolve)
  string(TOLOWER "${package}" module)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m "${module}.config"
    OUTPUT_VARIABLE "${package}_DIR"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
  )
endforeach()
find_package(NGSolve CONFIG REQUIRED)

add_executable(blocked_gradient blocked_gradient.cpp)
target_compile_features(blocked_gradient PRIVATE cxx_std_20)
target_link_libraries(blocked_gradient PRIVATE ngsolve Python3::Python Catch2::Catch2WithMain)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Keep libpython for the transitive nanobind and Netgen libraries.
  target_link_options(blocked_gradient PRIVATE "LINKER:--no-as-needed")
endif()
configure_file(square.vol square.vol COPYONLY)

Python3_add_library(blocked_gradient_probe MODULE blocked_gradient_probe.cpp)
target_compile_features(blocked_gradient_probe PRIVATE cxx_std_20)
target_link_libraries(blocked_gradient_probe PRIVATE ngsolve)
