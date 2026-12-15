cmake_minimum_required(VERSION 3.16)
project(nibblx_sprint VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(nibblx_sprint INTERFACE)
target_include_directories(nibblx_sprint INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_sprint tests/test_sprint.cpp)
target_link_libraries(test_sprint PRIVATE nibblx_sprint)
target_compile_options(test_sprint PRIVATE -O3 -march=native -Wall -Wextra -Werror)

add_executable(bench_sprint benchmarks/bench_sprint.cpp)
target_link_libraries(bench_sprint PRIVATE nibblx_sprint)
target_compile_options(bench_sprint PRIVATE -O3 -march=native -Wall -Wextra -Werror)
